# CNN Project: Cat vs Dog Classification with PyTorch

This project teaches how to build a Convolutional Neural Network from scratch for a binary image classification problem: cat vs dog.

The code is intentionally written with many comments so you can learn:

- how images are loaded
- how a CNN processes tensors
- why BCEWithLogitsLoss is used for binary classification
- how training, validation, and testing work
- how to interpret accuracy, precision, recall, and a confusion matrix

## Dataset Path

The dataset location is configured with environment variables.

By default, the project reads from:

`DATASET_ROOT=data/PetImages`

Expected class folders inside `DATASET_ROOT`:

- `Cat`
- `Dog`

If you want to pull the dataset from Google Cloud Storage instead of keeping a fixed local path:

1. Copy `.env.example` to `.env`
2. Authenticate with Application Default Credentials:

```bash
gcloud auth application-default login
gcloud config set project project-2c7527fa-c3bf-44de-9df
```

3. Fill in your bucket values in `.env`
4. Set `USE_GCS_DATASET=true`

Expected bucket layout:

```text
catdog_br9ce/
├── Cat/
└── Dog/
```

If your bucket uses a nested folder such as `PetImages/Cat/...`, set:

```env
GCS_DATASET_PREFIX=PetImages
```

## Project Structure

```text
.
├── README.md
├── data/
│   └── training_curve.png            # created after training
├── inference_dataset/
├── models/
│   ├── __init__.py
│   ├── cnn_model.py
│   └── cat_dog_cnn_best.pth          # created after training
├── utils/
│   ├── __init__.py
│   ├── dataset.py
│   └── train_utils.py
├── train.py
├── evaluate.py
└── inference.py
```

## CNN Architecture

The model contains:

- 3 convolution blocks
- ReLU activation after each convolution
- MaxPooling after each block
- a fully connected classifier
- dropout before the final output layer

### Tensor Shapes Through the Network

If input images are resized to `128 x 128`, then one batch has shape:

`[batch_size, 3, 128, 128]`

After block 1:

`[batch_size, 32, 64, 64]`

After block 2:

`[batch_size, 64, 32, 32]`

After block 3:

`[batch_size, 128, 16, 16]`

After flatten:

`[batch_size, 32768]`

Final output:

`[batch_size, 1]`

This final value is a logit, not yet a probability.

## Why ReLU?

ReLU stands for Rectified Linear Unit.

It is used because:

- it introduces non-linearity
- it is simple and efficient
- it helps deep networks learn complex visual patterns

## Why MaxPooling?

MaxPooling reduces width and height while keeping the strongest features.

This helps because:

- computation becomes cheaper
- the model becomes more focused on important signals
- small input shifts become less harmful

## Why BCEWithLogitsLoss?

This is the right loss for binary classification when the model outputs one raw score per image.

It combines:

- a Sigmoid step
- binary cross entropy

in one numerically stable function.

That means:

- you should not add a Sigmoid layer inside the model for training
- during evaluation, you can apply `torch.sigmoid()` to convert logits into probabilities

## Why Adam?

Adam is a strong default optimizer because:

- it adapts learning rates automatically
- it usually trains faster than plain SGD on beginner projects
- it is easy to use and works well on many CNN tasks

## Hyperparameters

Default choices in `train.py`:

- batch size: `32`
- learning rate: `0.001`
- epochs: `5`
- image size: `128`
- dropout: `0.30`

### Why these choices?

- Batch size 32 is a common balance between speed and memory usage.
- Learning rate 0.001 is a common Adam starting point.
- 5 epochs is enough for a first learning run without waiting too long.
- 128x128 images preserve useful detail while keeping training manageable.
- Dropout 0.30 helps reduce overfitting.

## Overfitting

Overfitting means the model learns the training set too specifically and performs worse on unseen data.

A common warning sign is:

- training loss keeps improving
- validation loss stops improving or gets worse

This project saves the best model according to validation loss so you can avoid keeping a worse later checkpoint.

## How Backpropagation Works

During training:

1. The model makes predictions.
2. The loss function measures prediction error.
3. `loss.backward()` computes gradients.
4. The optimizer updates weights using those gradients.
5. The process repeats for many batches and epochs.

This is how the CNN slowly learns filters that separate cats from dogs.

## How to Run

From the project root:

```bash
python train.py
```

After training:

```bash
python evaluate.py
```

To predict one image, for example a photo of your cat:

```bash
python inference.py --image "C:\path\to\your\cat_photo.jpg"
```

You can also pass a custom checkpoint path:

```bash
python inference.py --image "C:\path\to\your\cat_photo.jpg" --checkpoint "models\cat_dog_cnn_best.pth"
```

## Expected Output

During training, you will see:

- batch progress
- training loss
- validation loss
- validation accuracy, precision, recall
- saved best model checkpoint

During evaluation, you will see:

- test accuracy
- test precision
- test recall
- confusion matrix
- example predictions

During inference, you will see:

- the predicted class
- the cat probability
- the dog probability

## Python Packages You Need

Install these if they are not already available:

```bash
pip install -r requirements.txt
```
