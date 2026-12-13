import random
import numpy as np
from collections import deque

def compute_n_step_transition(n_step_buffer, gamma):
    state, action = n_step_buffer[0][0], n_step_buffer[0][1]
    discounted_reward = 0.0
    next_state = n_step_buffer[-1][3]
    done = n_step_buffer[-1][4]

    for i, (_, _, reward, transition_next_state, transition_done) in enumerate(n_step_buffer):
        discounted_reward += (gamma ** i) * reward
        next_state = transition_next_state
        done = transition_done

        if transition_done:
            break

    return state, action, discounted_reward, next_state, done


class StandardReplay:
    def __init__(self, capacity, n_step=1, gamma=0.99):
        self.memory = deque(maxlen=capacity)
        self.n_step = n_step
        self.gamma = gamma
        self.n_step_buffer = deque(maxlen=n_step)

    def push(self, state, action, reward, next_state, done):
        if self.n_step == 1:
            self.memory.append((state, action, reward, next_state, done))
            return

        self.n_step_buffer.append((state, action, reward, next_state, done))

        if len(self.n_step_buffer) < self.n_step and not done:
            return

        transition = compute_n_step_transition(self.n_step_buffer, self.gamma)
        self.memory.append(transition)

        if done:
            while len(self.n_step_buffer) > 1:
                self.n_step_buffer.popleft()
                transition = compute_n_step_transition(self.n_step_buffer, self.gamma)
                self.memory.append(transition)
            self.n_step_buffer.clear()

    def sample(self, batch_size):
        memory_list = list(self.memory)
        indices = np.array(random.sample(range(len(memory_list)), batch_size))
        batch = [memory_list[i] for i in indices]

        states, actions, rewards, next_states, dones = [], [], [], [], []
        for state, action, reward, next_state, done in batch:
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)

        weights = np.ones(batch_size)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
            indices,
            weights,
        )

    def update_priorities(self, indices, td_errors):
        pass

    def __len__(self):
        return len(self.memory)


class PrioritizedReplay:
    def __init__(
        self,
        capacity,
        alpha=0.6,
        beta=0.4,
        beta_increment=1e-3,
        n_step=1,
        gamma=0.99,
        priority_eps=1e-6,
    ):
        self.memory = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.n_step = n_step
        self.gamma = gamma
        self.priority_eps = priority_eps
        self.n_step_buffer = deque(maxlen=n_step)

    def push(self, state, action, reward, next_state, done):
        if self.n_step == 1:
            self.memory.append((state, action, reward, next_state, done))
            self.priorities.append(max(self.priorities, default=1.0))
            return

        self.n_step_buffer.append((state, action, reward, next_state, done))

        if len(self.n_step_buffer) < self.n_step and not done:
            return

        transition = compute_n_step_transition(self.n_step_buffer, self.gamma)
        self.memory.append(transition)
        self.priorities.append(max(self.priorities, default=1.0))

        if done:
            while len(self.n_step_buffer) > 1:
                self.n_step_buffer.popleft()
                transition = compute_n_step_transition(self.n_step_buffer, self.gamma)
                self.memory.append(transition)
                self.priorities.append(max(self.priorities, default=1.0))
            self.n_step_buffer.clear()

    def sample(self, batch_size):
        priorities = np.array(self.priorities, dtype=np.float32)
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.memory), batch_size, p=probs)

        memory_list = list(self.memory)
        batch = [memory_list[i] for i in indices]

        weights = (len(self.memory) * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        self.beta = min(1.0, self.beta + self.beta_increment)

        states, actions, rewards, next_states, dones = [], [], [], [], []
        for state, action, reward, next_state, done in batch:
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
            indices,
            np.array(weights),
        )

    def update_priorities(self, indices, td_errors):
        priorities = list(self.priorities)
        for i, td_error in zip(indices, td_errors):
            priorities[i] = abs(td_error) + self.priority_eps
        self.priorities = deque(priorities, maxlen=self.memory.maxlen)

    def __len__(self):
        return len(self.memory)