import numpy as np
from unittest.mock import patch

from nn.gpt import GPT, GPTConfig
from data_tools.dataset import LanguageModelDataset
from training.trainer import Trainer, TrainingConfig


def create_trainer(max_steps: int = 100) -> Trainer:
    np.random.seed(42)

    # Simple, predictable repeating corpus.
    token_ids = np.tile(
        np.array([0, 1, 2, 3], dtype=np.int64),
        128,
    )

    train_dataset = LanguageModelDataset(
        token_ids[:384],
        sequence_length=8,
    )

    val_dataset = LanguageModelDataset(
        token_ids[384:],
        sequence_length=8,
    )

    model = GPT(
        GPTConfig(
            vocab_size=8,
            context_length=8,
            embedding_dim=16,
            num_heads=2,
            num_layers=1,
            expansion_factor=4,
        )
    )

    config = TrainingConfig(
        batch_size=4,
        sequence_length=8,
        max_steps=max_steps,
        learning_rate=0.01,
        min_learning_rate=0.001,
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        eval_interval=20,
        eval_batches=4,
    )

    return Trainer(
        model,
        train_dataset,
        val_dataset,
        config,
    )


def test_initialization() -> None:
    trainer = create_trainer()

    assert trainer.model.num_parameters() > 0
    assert len(trainer.train_dataset) > 0
    assert len(trainer.val_dataset) > 0

    print("Initialization passed.")


def test_training_step() -> None:
    trainer = create_trainer()

    before = [
        p.data.copy()
        for p in trainer.model.parameters()
    ]

    loss = trainer.train_step(0)

    assert isinstance(loss, float)
    assert np.isfinite(loss)
    assert loss >= 0

    after = trainer.model.parameters()

    # At least one parameter must have changed.
    assert any(
        not np.array_equal(old, new.data)
        for old, new in zip(before, after)
    )

    for p in after:
        assert np.all(np.isfinite(p.data))
        assert np.all(np.isfinite(p.grad))
        assert p.grad.shape == p.data.shape

    print("Training step passed.")


def test_gradient_reset() -> None:
    trainer = create_trainer()

    with patch.object(
        trainer.optimizer,
        "zero_grad",
        wraps=trainer.optimizer.zero_grad,
    ) as zero_grad:
        trainer.train_step(0)
        zero_grad.assert_called_once()

    print("Gradient reset passed.")


def test_evaluation() -> None:
    trainer = create_trainer()

    loss = trainer.evaluate(
        trainer.val_dataset,
        num_batches=4,
    )

    assert isinstance(loss, float)
    assert np.isfinite(loss)
    assert loss >= 0

    print("Evaluation passed.")


def test_evaluation_isolation() -> None:
    trainer = create_trainer()

    # Establish nonzero gradients and optimizer state.
    trainer.train_step(0)

    params_before = [
        p.data.copy()
        for p in trainer.model.parameters()
    ]

    grads_before = [
        p.grad.copy()
        for p in trainer.model.parameters()
    ]

    lr_before = trainer.optimizer.learning_rate

    trainer.evaluate(
        trainer.val_dataset,
        num_batches=4,
    )

    for p, old_data, old_grad in zip(
        trainer.model.parameters(),
        params_before,
        grads_before,
    ):
        np.testing.assert_array_equal(
            p.data, old_data
        )

        np.testing.assert_array_equal(
            p.grad, old_grad
        )

    assert trainer.optimizer.learning_rate == lr_before

    print("Evaluation isolation passed.")


def test_scheduler() -> None:
    trainer = create_trainer()

    initial_lr = trainer.optimizer.learning_rate

    for step in range(10):
        trainer.train_step(step)

    final_lr = trainer.optimizer.learning_rate

    assert final_lr < initial_lr
    assert final_lr >= trainer.config.min_learning_rate

    print(
        f"Scheduler passed: "
        f"{initial_lr:.6f} -> {final_lr:.6f}"
    )


def test_learning() -> None:
    trainer = create_trainer()

    initial_loss = trainer.evaluate(
        trainer.train_dataset,
        num_batches=4,
    )

    for step in range(trainer.config.max_steps):
        trainer.train_step(step)

    final_loss = trainer.evaluate(
        trainer.train_dataset,
        num_batches=4,
    )

    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")

    # Require at least a 50% reduction in loss.
    assert final_loss < initial_loss * 0.5

    print("Learning convergence passed.")


def test_full_training_loop() -> None:
    trainer = create_trainer(max_steps=5)

    trainer.train()

    print("Full training loop passed.")


if __name__ == "__main__":
    test_initialization()
    test_training_step()
    test_gradient_reset()
    test_evaluation()
    test_evaluation_isolation()
    test_scheduler()
    test_learning()
    test_full_training_loop()

    print("\nAll trainer tests passed.")