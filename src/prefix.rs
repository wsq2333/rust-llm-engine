//! A radix tree with one complete token page per edge. Nodes are identified by
//! their canonical physical page; an engine instance is one cache namespace.
use crate::{BlockId, pool::BlockPool};
use std::collections::BTreeMap;
type Children = BTreeMap<Vec<u32>, BlockId>;
struct Node {
    parent: Option<BlockId>,
    children: Children,
    used: u64,
}
#[derive(Default)]
pub(crate) struct PrefixCache {
    roots: Children,
    nodes: BTreeMap<BlockId, Node>,
    clock: u64,
}
impl PrefixCache {
    fn child(&self, parent: Option<BlockId>, tokens: &[u32]) -> Option<BlockId> {
        let children = match parent {
            Some(id) => &self.nodes[&id].children,
            None => &self.roots,
        };
        children.get(tokens).copied()
    }
    pub fn acquire(&mut self, prompt: &[u32], size: usize, pool: &mut BlockPool) -> Vec<BlockId> {
        self.clock += 1;
        let mut blocks = Vec::new();
        for page in prompt[..prompt.len() - 1].chunks_exact(size) {
            let Some(id) = self.child(blocks.last().copied(), page) else {
                break;
            };
            self.nodes.get_mut(&id).unwrap().used = self.clock;
            pool.share(id);
            blocks.push(id);
        }
        blocks
    }
    pub fn publish(
        &mut self,
        tokens: &[u32],
        blocks: &[BlockId],
        size: usize,
        pool: &mut BlockPool,
    ) {
        let mut parent = None;
        for (page, &block) in tokens.chunks_exact(size).zip(blocks) {
            match self.child(parent, page) {
                // Keep the request's private page, but index its suffix under
                // the canonical branch published by the other cold miss.
                Some(existing) => {
                    parent = Some(existing);
                    continue;
                }
                None => {
                    let children = match parent {
                        Some(id) => &mut self.nodes.get_mut(&id).unwrap().children,
                        None => &mut self.roots,
                    };
                    children.insert(page.to_vec(), block);
                    self.nodes.insert(
                        block,
                        Node {
                            parent,
                            children: Children::new(),
                            used: self.clock,
                        },
                    );
                    pool.cache(block);
                }
            }
            parent = Some(block);
        }
    }
    pub fn evict(&mut self, pool: &mut BlockPool) -> Vec<BlockId> {
        // Prefer LRU leaves. A private copy can leave a cache-only parent
        // with live descendants, so leaf-only eviction can strand capacity.
        let Some((&block, _)) = self
            .nodes
            .iter()
            .filter(|(id, _)| pool.cache_only(**id))
            .min_by_key(|(_, node)| (!node.children.is_empty(), node.used))
        else {
            return Vec::new();
        };
        let siblings = match self.nodes[&block].parent {
            Some(id) => &mut self.nodes.get_mut(&id).unwrap().children,
            None => &mut self.roots,
        };
        siblings.retain(|_, id| *id != block);
        let mut removed = vec![block];
        let mut index = 0;
        while index < removed.len() {
            let id = removed[index];
            let node = self.nodes.remove(&id).unwrap();
            removed.extend(node.children.into_values());
            pool.uncache(id);
            index += 1;
        }
        removed
    }
}

#[cfg(test)]
impl PrefixCache {
    pub(crate) fn paths(&self, size: usize) -> BTreeMap<BlockId, Vec<u32>> {
        let mut paths = BTreeMap::new();
        let mut stack = vec![(None, &self.roots, Vec::new())];
        while let Some((parent, children, path)) = stack.pop() {
            for (tokens, &id) in children {
                assert_eq!(tokens.len(), size);
                assert_eq!(self.nodes[&id].parent, parent);
                let mut key = path.clone();
                key.extend(tokens);
                assert!(
                    paths.insert(id, key.clone()).is_none(),
                    "duplicate or cyclic link"
                );
                stack.push((Some(id), &self.nodes[&id].children, key));
            }
        }
        assert_eq!(paths.len(), self.nodes.len(), "unreachable cache nodes");
        paths
    }
}
