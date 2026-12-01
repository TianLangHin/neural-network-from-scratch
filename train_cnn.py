from collections import namedtuple
from collections.abc import Generator
from functools import reduce
from time import perf_counter
import argparse
import numpy as np
import os

from architectures import cifar10_nn, fashion_mnist_nn, mnist_nn
from loss import BinaryCrossEntropy, CrossEntropyWithSoftmax, Loss
from nn import NeuralNetwork
from optimiser import AdamW, CosineAnnealing, GradientDescent, Optimiser


CNNTrainingConfig = namedtuple('CNNTrainingConfig', [
    # Training settings
    'epochs',
    'batch_size',
    'data_size',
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


def preprocess(data: Data, data_size: int) -> Data:
    x_train, x_test, y_train_raw, y_test_raw = data

    # For the input images, we reshape to a 1-channel 4D tensor
    # if the images are single-channel. Otherwise, we transpose
    # the axes since the colour channel is stored in the last.
    # We also normalise the images from the 0-255 range to 0-1.
    if len(x_train.shape) == 3:
        b, h, w = x_train.shape
        x_train = x_train.reshape(b, 1, h, w) / 255
    elif len(x_train.shape) == 4:
        x_train = x_train.transpose([0, 3, 1, 2]) / 255

    if len(x_test.shape) == 3:
        b, h, w = x_test.shape
        x_test = x_test.reshape(b, 1, h, w) / 255
    elif len(x_test.shape) == 4:
        x_test = x_test.transpose([0, 3, 1, 2]) / 255

    # We reshape the training and testing targets to allow for
    # one-hot encoding according to their label values.
    y_train_dim = y_train_raw.max() + 1
    if y_train_dim == 2:
        y_train = y_train_raw.reshape(-1, 1)
    else:
        y_train = np.zeros([y_train_raw.shape[0], y_train_dim])
        for i in range(y_train_raw.shape[0]):
            y_train[i, y_train_raw[i]] = 1

    y_test_dim = y_test_raw.max() + 1
    if y_test_dim == 2:
        y_test = y_test_raw.reshape(-1, 1)
    else:
        y_test = np.zeros([y_test_raw.shape[0], y_test_dim])
        for i in range(y_test_raw.shape[0]):
            y_test[i, y_test_raw[i]] = 1

    return (x_train[:data_size, :, :, :], x_test[:data_size, :, :, :],
            y_train[:data_size, :], y_test[:data_size, :])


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
        x_batch = x_shuffled[batch_num : batch_num + batch_size, :, :, :]
        y_batch = y_shuffled[batch_num : batch_num + batch_size, :]

        yield x_batch, y_batch


def evaluate(nn: NeuralNetwork, loss_fn: Loss, x: np.ndarray, y: np.ndarray,
             *, batch_size: int) -> tuple[float, float]:
    # Initialise the container for the loss and accuracy values.
    loss = np.zeros([x.shape[0], 1])
    acc = np.zeros([x.shape[0], 1])

    # The metrics are calculated in batches as per `batch_size`.
    for batch_num in range(0, x.shape[0], batch_size):
        x_batch = x[batch_num : batch_num + batch_size, :, :, :]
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


def train_cnn(nn: NeuralNetwork, opt: Optimiser, loss_fn: Loss,
              data: Data, config: CNNTrainingConfig) -> NeuralNetwork:
    # First initialise the data shuffling RNG and the learning rate scheduler,
    # then extract the required samples from each data partition.
    data_shuffler = np.random.Generator(np.random.MT19937(config.shuffle_seed))
    lr_schedule = CosineAnnealing(
        lr_max=config.lr_max, lr_min=config.lr_min, t_max=config.epochs)
    x_train, x_test, y_train, y_test = preprocess(data, config.data_size)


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


def main(config: CNNTrainingConfig):
    # For the chosen dataset, the suitable sample architecture is chosen,
    # as well as the required loss function.
    loss_fn: Loss
    match config.dataset:
        case 'cifar10':
            nn = cifar10_nn(config.network_seed)
            data = tuple(
                np.load(os.path.join('data', f'cifar10-{part}.npy'))
                for part in ('train-x', 'test-x', 'train-y', 'test-y'))
            loss_fn = CrossEntropyWithSoftmax()
        case 'fashion_mnist':
            nn = fashion_mnist_nn(config.network_seed)
            data = tuple(
                np.load(os.path.join('data', f'fashion_mnist-{part}.npy'))
                for part in ('train-x', 'test-x', 'train-y', 'test-y'))
            loss_fn = CrossEntropyWithSoftmax()
        case 'mnist':
            nn = mnist_nn(config.network_seed)
            data = tuple(
                np.load(os.path.join('data', f'mnist-{part}.npy'))
                for part in ('train-x', 'test-x', 'train-y', 'test-y'))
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
    train_cnn(nn, opt, loss_fn, data, config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train for')
    parser.add_argument('--batch_size', type=int, default=32, help='Number of data points in each batch')
    parser.add_argument('--data_size', type=int, default=1000, help='The number of data points to use for training')
    parser.add_argument('--dataset', type=str, default='mnist', help='Which dataset to train on')
    parser.add_argument('--shuffle_seed', type=int, default=31415926, help='Seed for RNG in data shuffling during training')
    parser.add_argument('--split_seed', type=int, default=3141592, help='Seed for splitting the dataset')
    parser.add_argument('--network_seed', type=int, default=314159, help='Seed for initialising the weights in the network')
    parser.add_argument('--optimiser', type=str, default='adam', help='Optimiser type')
    parser.add_argument('--lr_max', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--lr_min', type=float, default=0, help='Final learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='Weight decay parameter')

    config = CNNTrainingConfig(**vars(parser.parse_args()))
    main(config)
