from collections import namedtuple
from collections.abc import Generator
from functools import reduce
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from time import perf_counter
import argparse
import numpy as np

from architectures import iris_nn, wisconsin_nn
from loss import BinaryCrossEntropy, CrossEntropyWithSoftmax, Loss
from nn import NeuralNetwork
from optimiser import AdamW, CosineAnnealing, GradientDescent, Optimiser


MLPTrainingConfig = namedtuple('MLPTrainingConfig', [
    # Training settings
    'epochs',
    'batch_size',
    'test_size',
    # Dataset settings
    'dataset',
    'shuffle_seed',
    'split_seed',
    # Model settings
    'network_seed',
    # Optimiser settings
    'optimiser',
    'lr_max',
    'lr_min',
    'weight_decay',
])


type Data = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# Utility to conduct a train-test split and z-score normalise
# the input features based on the training set to prevent data leakage.
def split_and_normalise(x: np.ndarray, y: np.ndarray,
                        test_size: float, seed: int) -> Data:
    # First, we one-hot encode `y` into `y_true`.
    # The number of dimensions depends on the maximum integer label found.
    y_dim = y.max() + 1
    if y_dim == 2:
        # If there are two labels, then just a single column is needed
        # to encode a 0-1 outcome.
        y_true = y.reshape(-1, 1)
    else:
        # Otherwise, there are `n` dimensions needed for `n` possible values.
        y_true = np.zeros([y.shape[0], y_dim])
        for i in range(y.shape[0]):
            y_true[i, y[i]] = 1

    # We make use of the train-test split functionality of scikit-learn.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y_true, test_size=test_size, random_state=seed, stratify=y_true)

    # Finally, we take the mean and variance of each column
    # (aggregating statistics across rows), then standardise.
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)

    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    return x_train, x_test, y_train, y_test


# Utility to iterate through batches of a dataset.
def load_shuffled_batch(
        rng: np.random.Generator,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int) -> Generator[tuple[np.ndarray, np.ndarray]]:
    # First, generate a random permutation of entries,
    # where each row is a particular data point.
    index_mapping = np.arange(x.shape[0])
    rng.shuffle(index_mapping)

    # The permuted indices are used to perform the shuffling.
    x_shuffled, y_shuffled = x[index_mapping, :], y[index_mapping, :]

    # Then, every batch is yielded one at a time.
    for batch_num in range(0, x.shape[0], batch_size):
        x_batch = x_shuffled[batch_num : batch_num + batch_size, :]
        y_batch = y_shuffled[batch_num : batch_num + batch_size, :]

        yield x_batch, y_batch


def evaluate(nn: NeuralNetwork, loss_fn: Loss, x: np.ndarray, y: np.ndarray,
             *, batch_size: int) -> tuple[float, float]:
    # Initialise the container for the loss and accuracy values.
    loss = np.zeros([x.shape[0], 1])
    acc = np.zeros([x.shape[0], 1])

    # The metrics are calculated in batches as per `batch_size`.
    for batch_num in range(0, x.shape[0], batch_size):
        x_batch = x[batch_num : batch_num + batch_size, :]
        y_batch = y[batch_num : batch_num + batch_size, :]

        # The neural network's forward pass is called in inference mode.
        y_pred = nn.forward(x_batch, training=False)

        batch_loss = loss_fn.compute(y_batch, y_pred, mean=False)
        if y_pred.shape[1] == 1:
            # If there is just one output, then it is binary classification.
            batch_acc = (y_batch == (y_pred >= 0.5).astype(y_batch.dtype))
        else:
            # Otherwise, it is multi-class classification,
            # where `argmax` is required across a one-hot encoding.
            classes_true = y_batch.argmax(axis=1, keepdims=True)
            classes_pred = y_pred.argmax(axis=1, keepdims=True)
            batch_acc = (classes_true == classes_pred)

        # The values calculated from each batch are placed into the container.
        loss[batch_num : batch_num + batch_size] = batch_loss
        acc[batch_num : batch_num + batch_size] = batch_acc

    return loss.mean(), acc.mean()


def train_mlp(nn: NeuralNetwork, opt: Optimiser, loss_fn: Loss,
              x: np.ndarray, y: np.ndarray,
              config: MLPTrainingConfig) -> NeuralNetwork:
    # First initialise the data shuffling RNG and the learning rate scheduler,
    # then split the dataset into the training and testing portions.
    data_shuffler = np.random.Generator(np.random.MT19937(config.shuffle_seed))
    lr_schedule = CosineAnnealing(
        lr_max=config.lr_max, lr_min=config.lr_min, t_max=config.epochs)
    x_train, x_test, y_train, y_test = split_and_normalise(
        x, y, config.test_size, config.split_seed)

    print(f'Number of training data points: {x_train.shape[0]}', flush=True)
    print(f'Number of testing data points: {x_test.shape[0]}', flush=True)

    # Main training loop (epochs).
    for epoch in range(1, config.epochs + 1):
        # Set the learning rate of the optimiser according to the schedule
        # at the start of the epoch.
        opt.set_lr(lr_schedule.get_lr())

        print(f'Epoch {epoch}', flush=True)

        # Within the epoch, we loop through the entire dataset in batches.
        train_start = perf_counter()
        for x, y_true in load_shuffled_batch(data_shuffler, x_train,
                                             y_train, config.batch_size):
            # Conduct the forward pass in training mode,
            # then the backpropagation step, then update the network
            # through an optimiser step (using the calculated gradients).
            y_pred = nn.forward(x, training=True)
            nn.backward(loss_fn.gradient(y_true, y_pred))
            opt.step()
        train_end = perf_counter()

        print(f'Time (Train): {train_end - train_start} seconds', flush=True)

        # Then, after the weight updates, we evaluate the model.
        # Batches of 512 are used for feasibility on the CPU
        # in case the dataset is large.
        eval_start = perf_counter()
        train_loss, train_acc = evaluate(nn, loss_fn,
                                         x_train, y_train, batch_size=512)
        test_loss, test_acc = evaluate(nn, loss_fn,
                                       x_test, y_test, batch_size=512)
        eval_end = perf_counter()

        print(f'Time (Eval): {eval_end - eval_start} seconds', flush=True)
        print(f'Train (Loss {train_loss}, Acc {train_acc})', end=', ')
        print(f'Test (Loss {test_loss}, Acc {test_acc})', flush=True)

    return nn


def main(config: MLPTrainingConfig):
    # For the chosen dataset, the suitable sample architecture is chosen,
    # as well as the required loss function.
    loss_fn: Loss
    match config.dataset:
        case 'wisconsin':
            nn = wisconsin_nn(config.network_seed)
            data = load_breast_cancer()
            loss_fn = BinaryCrossEntropy()
        case 'iris':
            nn = iris_nn(config.network_seed)
            data = load_iris()
            loss_fn = CrossEntropyWithSoftmax()
        case _:
            print('Please input a supported dataset.')
            return

    # Next, the correct optimiser type is chosen.
    opt: Optimiser
    match config.optimiser:
        case 'adam':
            opt = AdamW(nn.parameters(), nn.gradients(),
                        lr=config.lr_max, weight_decay=config.weight_decay)
        case 'gd':
            opt = GradientDescent(nn.parameters(), nn.gradients(),
                                  lr=config.lr_max)
        case _:
            print('Please input a supported optimiser.')
            return

    # The number of learnable parameters in the network is displayed.
    print('Learnable parameters:',
          sum(reduce(lambda a, b: a * b, p.shape) for p in nn.parameters()),
          flush=True)

    # Then, the training loop is executed.
    train_mlp(nn, opt, loss_fn, data.data, data.target, config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train for')
    parser.add_argument('--batch_size', type=int, default=32, help='Number of data points in each batch')
    parser.add_argument('--test_size', type=float, default=0.3, help='Proportion of data points set aside for testing')
    parser.add_argument('--dataset', type=str, default='wisconsin', help='Which dataset to train on')
    parser.add_argument('--shuffle_seed', type=int, default=31415926, help='Seed for RNG in data shuffling during training')
    parser.add_argument('--split_seed', type=int, default=3141592, help='Seed for splitting the dataset')
    parser.add_argument('--network_seed', type=int, default=314159, help='Seed for initialising the weights in the network')
    parser.add_argument('--optimiser', type=str, default='adam', help='Optimiser type')
    parser.add_argument('--lr_max', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--lr_min', type=float, default=0, help='Final learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='Weight decay parameter')

    config = MLPTrainingConfig(**vars(parser.parse_args()))
    main(config)
