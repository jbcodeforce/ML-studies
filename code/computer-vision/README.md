# Computer Vision

Deep learning examples, resnet, CNN and transfer learning with PyTorch and [fastai](https://pypi.org/project/fastai/)

## Scripts

| File | Description |
| --- | --- |
| `fashion_cnn.py` | Fashion MNIST CNN |
| `tiny_vgg.py` | TinyVGG architecture |
| `transfer_learning.py` | EfficientNet transfer learning |
| `engine.py`, `data_setup.py`, `utils.py` | Training utilities |

## Notebooks

| File | Description |
| --- | --- |
| `bird_forest.ipynb` | Using duckduckgo to get forest and bird images, and classify them using resnet and fastai skd |
| `computer_vision.ipynb` |  Use torchvision Nist fashion dataset, and define a neural net with 3 layers, 10 hidden variables for 784 input. There are 10 classes of clothes. Use cross entropy for loss function. implement the training and testing loop with pytorch |
| `Keras-CNN.ipynb`| |


Project `mammogram-mass`


## Environment

```sh
cd code && uv sync --extra pytorch
```
