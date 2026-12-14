// Compile the patched tracker's actual code with deterministic Metal statuses.
#[path = "../vendor/candle-core/src/metal_backend/completion.rs"]
mod completion;
use completion::Status;
use completion::{Completions, SubmittedBuffer};
use std::{cell::Cell, rc::Rc};

struct Buffer(Rc<Cell<Status>>, Status);
impl SubmittedBuffer for Buffer {
    fn status(&self) -> Status {
        self.0.get()
    }
    fn wait(&self) {
        self.0.set(self.1);
    }
}
fn submit(queue: &mut Completions<Buffer>, initial: Status, end: Status) -> Rc<Cell<Status>> {
    queue.before_submit().unwrap();
    let status = Rc::new(Cell::new(initial));
    queue.submitted(Buffer(status.clone(), end));
    status
}

#[test]
fn detects_retired_and_final_failures_and_drains_remaining_work() {
    let mut queue = Completions::new();
    for (first, last) in [
        (Status::Error, Status::Completed),
        (Status::Completed, Status::Error),
    ] {
        submit(&mut queue, first, first);
        let tail = submit(&mut queue, Status::Pending, last);
        assert!(queue.synchronize().is_err());
        assert_eq!(tail.get(), last);
        submit(&mut queue, Status::Pending, Status::Completed);
        queue.synchronize().unwrap();
    }
}

#[test]
fn keeps_unresolved_work_until_the_device_stops() {
    let mut queue = Completions::new();
    let head = submit(&mut queue, Status::Pending, Status::Pending);
    let tail = submit(&mut queue, Status::Pending, Status::Completed);
    assert!(queue.synchronize().is_err());
    assert_eq!(tail.get(), Status::Pending);
    head.set(Status::Error);
    assert!(queue.synchronize().is_err());
    assert_eq!(tail.get(), Status::Completed);
    queue.synchronize().unwrap();
}
