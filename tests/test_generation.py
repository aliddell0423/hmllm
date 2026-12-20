import numpy as np

from nn.gpt import GPT, GPTConfig


def test_generation():
    np.random.seed(42)

    model = GPT(
        GPTConfig(
            vocab_size=16,
            context_length=8,
            embedding_dim=16,
            num_heads=2,
            num_layers=1,
        )
    )

    prompt = np.array([[1, 2, 3]], dtype=np.int64)

    output = model.generate(
        prompt,
        max_new_tokens=20,
        temperature=0.0,
    )

    assert output.shape == (1, 23)
    assert output.dtype == np.int64

    # Original prompt must be preserved.
    np.testing.assert_array_equal(
        output[:, :3],
        prompt,
    )

    # All generated tokens must belong to the vocabulary.
    assert np.all(output >= 0)
    assert np.all(output < model.config.vocab_size)


def test_greedy():
    model = GPT(
        GPTConfig(
            vocab_size=16,
            context_length=8,
            embedding_dim=16,
            num_heads=2,
            num_layers=1,
        )
    )

    prompt = np.array([[1, 2, 3]], dtype=np.int64)

    logits = model(prompt).data
    expected = np.argmax(
        logits[:, -1, :],
        axis=-1,
    )

    output = model.generate(
        prompt,
        max_new_tokens=1,
        temperature=0.0,
    )

    np.testing.assert_array_equal(
        output[:, -1],
        expected,
    )

    print("Greedy decoding passed.")


def test_trained_generation():
    from tests.test_trainer import create_trainer

    trainer = create_trainer()

    for step in range(trainer.config.max_steps):
        trainer.train_step(step)

    prompt = np.array(
        [[0, 1, 2, 3]],
        dtype=np.int64,
    )

    output = trainer.model.generate(
        prompt,
        max_new_tokens=8,
        temperature=0.0,
    )

    expected = np.array(
        [[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(output, expected)

    print("Trained generation passed.")


if __name__ == "__main__":
    test_generation()
    test_greedy()
    test_trained_generation()

    print("All generation tests passed.")
