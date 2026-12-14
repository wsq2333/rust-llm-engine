use crate::BlockId;

// Each physical page has independent request, cache and in-flight ownership.
#[derive(Default)]
struct Page {
    requests: usize,
    cached: bool,
    batch: bool,
}
pub(crate) struct BlockPool {
    pages: Vec<Page>,
    free: Vec<BlockId>,
}
impl BlockPool {
    pub fn new(count: usize) -> Self {
        Self {
            pages: (0..count).map(|_| Page::default()).collect(),
            free: (0..count).rev().map(BlockId).collect(),
        }
    }
    pub fn free_count(&self) -> usize {
        self.free.len()
    }
    pub fn acquire(&mut self) -> Option<BlockId> {
        let id = self.free.pop()?;
        self.pages[id.0].requests = 1;
        Some(id)
    }
    pub fn share(&mut self, id: BlockId) {
        debug_assert!(self.pages[id.0].cached);
        self.pages[id.0].requests += 1;
    }
    pub fn cache(&mut self, id: BlockId) {
        debug_assert!(self.pages[id.0].requests > 0);
        self.pages[id.0].cached = true;
    }
    pub fn cache_only(&self, id: BlockId) -> bool {
        let p = &self.pages[id.0];
        p.cached && p.requests == 0 && !p.batch
    }
    pub fn pins(&self) -> usize {
        self.pages.iter().filter(|page| page.batch).count()
    }
    pub fn cached(&self) -> usize {
        self.pages.iter().filter(|page| page.cached).count()
    }
    pub fn cache_only_count(&self) -> usize {
        self.pages
            .iter()
            .filter(|p| p.cached && p.requests == 0 && !p.batch)
            .count()
    }
    pub fn uncache(&mut self, id: BlockId) {
        debug_assert!(self.pages[id.0].cached);
        self.pages[id.0].cached = false;
        self.recycle(id);
    }
    pub fn pin(&mut self, id: BlockId) {
        let page = &mut self.pages[id.0];
        debug_assert!(page.requests > 0 && !page.batch);
        page.batch = true;
    }
    pub fn release_request(&mut self, id: BlockId) -> bool {
        debug_assert!(self.pages[id.0].requests > 0);
        self.pages[id.0].requests -= 1;
        self.recycle(id)
    }
    pub fn unpin(&mut self, id: BlockId) -> bool {
        debug_assert!(self.pages[id.0].batch);
        self.pages[id.0].batch = false;
        self.recycle(id)
    }
    fn recycle(&mut self, id: BlockId) -> bool {
        let page = &self.pages[id.0];
        if page.requests == 0 && !page.cached && !page.batch {
            self.free.push(id);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
impl BlockPool {
    pub(crate) fn check_owners(
        &self,
        requests: &[usize],
        cached: &std::collections::BTreeSet<BlockId>,
        pinned: &std::collections::BTreeSet<BlockId>,
    ) {
        let free: std::collections::BTreeSet<_> = self.free.iter().copied().collect();
        assert_eq!(free.len(), self.free.len(), "duplicate free page");
        for (i, page) in self.pages.iter().enumerate() {
            let id = BlockId(i);
            assert_eq!(page.requests, requests[i], "request refs on {id:?}");
            assert_eq!(page.cached, cached.contains(&id));
            assert_eq!(page.batch, pinned.contains(&id));
            assert_eq!(
                free.contains(&id),
                requests[i] == 0 && !cached.contains(&id) && !pinned.contains(&id)
            );
        }
    }
}
