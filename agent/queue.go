package agent

import "sync"

type messageQueue struct {
	mu       sync.Mutex
	messages []AgentMessage
	mode     QueueMode
}

func newMessageQueue(mode QueueMode) *messageQueue {
	return &messageQueue{mode: mode}
}

func (q *messageQueue) enqueue(m AgentMessage) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.messages = append(q.messages, m)
}

func (q *messageQueue) clear() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.messages = nil
}

func (q *messageQueue) hasItems() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.messages) > 0
}

// drain removes queued messages according to mode.
func (q *messageQueue) drain() []AgentMessage {
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(q.messages) == 0 {
		return nil
	}
	if q.mode == QueueAll {
		out := append([]AgentMessage(nil), q.messages...)
		q.messages = nil
		return out
	}
	// one-at-a-time
	out := []AgentMessage{q.messages[0]}
	q.messages = q.messages[1:]
	return out
}

func (q *messageQueue) setMode(mode QueueMode) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if mode != "" {
		q.mode = mode
	}
}
