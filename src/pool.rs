use crate::BlockId;

// M1 pages have at most one request owner and one in-flight batch owner.
#[derive(Default)]
struct Page {
    request: bool,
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
        self.pages[id.0].request = true;
        Some(id)
    }
    pub fn pin(&mut self, id: BlockId) {
        let page = &mut self.pages[id.0];
        debug_assert!(page.request && !page.batch);
        page.batch = true;
    }
    pub fn release_request(&mut self, id: BlockId) -> bool {
        debug_assert!(self.pages[id.0].request);
        self.pages[id.0].request = false;
        self.recycle(id)
    }
    pub fn unpin(&mut self, id: BlockId) -> bool {
        debug_assert!(self.pages[id.0].batch);
        self.pages[id.0].batch = false;
        self.recycle(id)
    }
    fn recycle(&mut self, id: BlockId) -> bool {
        let page = &self.pages[id.0];
        if !page.request && !page.batch {
            self.free.push(id);
            true
        } else {
            false
        }
    }
}
