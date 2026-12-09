"""The student reads a history of noisy readings, and the actions that came before them.

Run with: python -m tests.test_distill
"""
import numpy as np

from agents.distill import HISTORY, IN_DIM, History, Student


def test_history_is_zero_padded_and_actions_precede_the_obs():
    hist = History()
    obs0 = np.arange(5, dtype=np.float32)
    hist.push_obs(obs0)
    first = hist.vector()
    assert first.shape == (IN_DIM,)
    assert IN_DIM == HISTORY * 5 + HISTORY * 4
    assert np.allclose(first[:35], 0.0)
    assert np.allclose(first[35:40], obs0)
    assert np.allclose(first[40:], 0.0)

    hist.push_action(2)
    obs1 = obs0 + 10
    hist.push_obs(obs1)
    second = hist.vector()
    assert np.allclose(second[30:35], obs0)
    assert np.allclose(second[35:40], obs1)
    assert np.allclose(second[-4:], [0, 0, 1, 0])
    assert np.allclose(first[40:], 0.0)
    print("ok history is zero-padded and the action lags the observation")


def test_student_input_is_the_history_only():
    student = Student()
    assert student.actor[0].weight.shape == (64, 72)
    feat = np.zeros(72, dtype=np.float32)
    action = student.act(feat, "cpu")
    assert action in (0, 1, 2, 3)
    print("ok student acts from the 72-number history")


if __name__ == "__main__":
    test_history_is_zero_padded_and_actions_precede_the_obs()
    test_student_input_is_the_history_only()
