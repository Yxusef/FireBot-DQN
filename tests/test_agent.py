import numpy as np
import torch
from agent import Agent, predict
from config import Training, FEATURES
from dqn import bellman
from evaluate import validate_policy
from replay_buffer import ReplayBuffer


def test_bellman():
    rewards = torch.tensor([5., -1.])
    future = torch.tensor([[10., 20.], [-3., -2.]], requires_grad=True)
    y = bellman(rewards, torch.tensor([True, False]), future, 0.5)
    assert torch.equal(y, torch.tensor([5., -2.])) and not y.requires_grad


def test_replay():
    b = ReplayBuffer(8, 42)
    x = np.zeros(FEATURES, np.float32)
    for i in range(9):
        b.add(x, i%5, i, x, False, True)
    x.fill(1)
    s, a, r, ns, term, trunc = b.sample(8)
    assert not s.any() and not ns.any() and trunc.all() and not term.any()
    assert set(r) == set(range(1, 9)) and not np.array_equal(r, b.sample(8)[2])


def test_update_and_sync():
    torch.set_num_threads(1)
    agent = Agent(Training(capacity=16, warmup=4, batch=4, sync=8,
                           epsilon_start=0., epsilon_min=0.))
    x = np.ones(FEATURES, np.float32)
    q = predict(agent.policy, x)
    assert q.shape == (5,) and np.isfinite(q).all() and agent.select(x)[0] == q.argmax()
    for _ in range(3):
        assert agent.observe(x, 1, -3, x, False, False) is None
    result = agent.observe(x, 1, -3, x, False, False)
    assert np.isfinite(result["loss"]) and result["grad_norm"] > 0
    assert not np.array_equal(q, predict(agent.policy, x))
    np.testing.assert_array_equal(q, predict(agent.target, x))
    for _ in range(4):
        agent.observe(x, 1, 2, x, True, False)
    np.testing.assert_array_equal(predict(agent.policy, x), predict(agent.target, x))
    assert agent.updates == 2 and agent.syncs == 1
    assert all(p.grad is None for p in agent.target.parameters())
    before = [p.clone() for p in agent.policy.parameters()]
    rows = validate_policy(agent.policy, 1, 3)
    assert len(rows) == 3 and all(torch.equal(a,b) for a,b in zip(before,agent.policy.parameters()))


def test_relative_encoding():
    from dqn import DQN
    from config import SIZE
    net = DQN(relative=True)
    for index in range(SIZE**2):
        permutation = net.indices[index]
        assert permutation.unique().numel() == SIZE**2
        assert permutation[SIZE**2//2] == index
    q = net(torch.zeros((4, FEATURES)))
    assert q.shape == (4, 5) and torch.isfinite(q).all()
