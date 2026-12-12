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
                Some(existing) if existing != block => break, // Another miss published the canonical branch first.
                Some(_) => (),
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
    pub fn evict(&mut self, pool: &mut BlockPool) -> Option<BlockId> {
        let (&block, _) = self
            .nodes
            .iter()
            .filter(|(id, node)| node.children.is_empty() && pool.cache_only(**id))
            .min_by_key(|(_, node)| node.used)?;
        let node = self.nodes.remove(&block).unwrap();
        let siblings = match node.parent {
            Some(id) => &mut self.nodes.get_mut(&id).unwrap().children,
            None => &mut self.roots,
        };
        siblings.retain(|_, id| *id != block);
        pool.uncache(block);
        Some(block)
    }
}
