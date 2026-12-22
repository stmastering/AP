/// Bounded state-snapshot history. Pixel buffers must never be stored here.
#[derive(Debug, Clone)]
pub struct History<T> { past: Vec<T>, current: T, future: Vec<T>, capacity: usize }
impl<T: Clone + PartialEq> History<T> {
    pub fn new(initial: T, capacity: usize) -> Self {
        Self { past: Vec::new(), current: initial, future: Vec::new(), capacity }
    }
    pub fn current(&self) -> &T { &self.current }
    pub fn commit(&mut self, next: T) {
        // A no-op edit must not create an undo step or discard the redo branch.
        if next == self.current { return; }
        if self.capacity > 0 {
            self.past.push(self.current.clone());
            if self.past.len() > self.capacity { self.past.remove(0); }
        }
        self.current = next;
        self.future.clear();
    }
    pub fn undo(&mut self) -> bool {
        if let Some(previous) = self.past.pop() {
            self.future.push(std::mem::replace(&mut self.current, previous)); true
        } else { false }
    }
    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.future.pop() {
            self.past.push(std::mem::replace(&mut self.current, next)); true
        } else { false }
    }
    pub fn can_undo(&self) -> bool { !self.past.is_empty() }
    pub fn can_redo(&self) -> bool { !self.future.is_empty() }
}
#[cfg(test)]
mod tests {
    use super::History;
    #[test] fn undo_redo_and_branching() {
        let mut h = History::new(0, 4); h.commit(1); h.commit(2);
        assert!(h.undo()); assert_eq!(*h.current(), 1);
        assert!(h.redo()); assert_eq!(*h.current(), 2);
        assert!(h.undo()); h.commit(7); assert!(!h.can_redo());
        assert_eq!(*h.current(), 7);
    }
    #[test] fn identical_commit_preserves_redo_branch() {
        let mut h = History::new(0, 4);
        h.commit(1);
        assert!(h.undo());
        h.commit(0);
        assert!(h.can_redo());
        assert!(h.redo());
        assert_eq!(*h.current(), 1);
    }
    #[test] fn identical_commit_does_not_consume_capacity() {
        let mut h = History::new(0, 2);
        h.commit(0);
        h.commit(1);
        h.commit(1);
        h.commit(2);
        assert!(h.undo());
        assert_eq!(*h.current(), 1);
        assert!(h.undo());
        assert_eq!(*h.current(), 0);
        assert!(!h.can_undo());
    }
    #[test] fn undo_capacity_keeps_only_recent_snapshots() {
        let mut h = History::new(0, 2);
        h.commit(1);
        h.commit(2);
        h.commit(3);
        assert!(h.undo());
        assert_eq!(*h.current(), 2);
        assert!(h.undo());
        assert_eq!(*h.current(), 1);
        assert!(!h.can_undo());
    }
    #[test] fn zero_capacity_disables_undo() {
        let mut h = History::new(0, 0); h.commit(1); assert!(!h.can_undo());
    }
}
