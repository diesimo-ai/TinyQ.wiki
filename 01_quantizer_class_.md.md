# Chapter 1: Quantizer Class

Welcome to the TinyQ tutorial! In this first chapter, we'll meet the main tool you'll use to make your PyTorch models more efficient: the `Quantizer` class.

## Why Do We Need a Quantizer?

Imagine you have a powerful PyTorch model, maybe one downloaded from the Hugging Face Hub. These models often use a lot of memory and require significant computation power because they store and process numbers with high precision (like standard floating-point numbers, `float32`).

For deploying these models on devices with limited resources (like mobile phones or edge devices) or for simply running them faster and cheaper, we often use a technique called **quantization**. This means reducing the precision of the numbers in the model, for example, from 32-bit floating-point numbers to 8-bit integers (`int8`). This dramatically shrinks the model size and speeds up calculations.

However, converting a large, complex model layer by layer manually can be tedious and error-prone. This is where the `TinyQ` `Quantizer` comes in!

## Introducing the Quantizer Class

The `Quantizer` class in `TinyQ` is your central command center for the quantization process. Think of it as an expert conductor for your model's orchestra.

Its main job is to take your standard PyTorch model and automatically transform it into a quantized version. It knows how to find the right parts of your model (specifically, the `nn.Linear` layers, which are common in many models) and replace them with special, optimized layers that work with lower precision numbers.

You just tell the `Quantizer` two things:
1.  Which model you want to quantize.
2.  Which **quantization method** you want to use (like shrinking numbers down to 8 bits for weights and keeping activations at 32 bits, known as W8A32).

The `Quantizer` then handles all the heavy lifting of swapping out layers and preparing them for efficient computation.

## How to Use the Quantizer

Using the `Quantizer` is straightforward. You typically follow these steps:

1.  Load your regular PyTorch model.
2.  Create an instance of the `Quantizer` class, giving it your model.
3.  Call the `quantize()` method on the `Quantizer` instance, specifying the desired method.

Let's look at a simple example based on the `TinyQ` quick start guide found in the `README.md` and `examples.py` files.

First, you need to load a PyTorch model. `TinyQ` includes utility functions for this, but how you load the model isn't specific to the `Quantizer` itself.

```python
from utils import load_model
import torch

# Assume your model is downloaded locally
model_path = "./models/facebook/opt-125m"

# Load the model using a utility function
# The details of load_model are covered in [Model Handling & Utilities](07_model_handling___utilities__.md)
model, tokenizer = load_model(
    model_path,
    device_map='cpu', # Load to CPU first
    torch_dtype=torch.float32 # Ensure it's in standard float32 precision
)

print("Original model loaded!")
# print(model) # Uncomment to see the original model structure
```

Once you have your standard `float32` PyTorch model loaded, you can create the `Quantizer` and quantize the model.

```python
from tinyq import Quantizer

# 1. Load your model (done in the previous snippet)

# 2. Initialize the quantizer with your model
# The Quantizer takes your original model as input
quantizer = Quantizer(model)

# 3. Quantize the model
# We choose the 'w8a32' method here
# The details of different methods like W8A32 and W8A16 are in [Quantization Methods (W8A32, W8A16)](02_quantization_methods__w8a32__w8a16__.md)
quantized_model = quantizer.quantize(q_method="w8a32")

print("Model has been quantized!")
# print(quantized_model) # Uncomment to see the *new* model structure
```

That's it! The `quantize()` method does the work behind the scenes. It returns the `quantized_model`, which you can then use for inference (making predictions) just like you would the original model, but now it should be smaller and potentially faster.

## What Happens Inside the Quantizer?

The `Quantizer`'s core job, specifically within its `quantize()` method, is to orchestrate the replacement of standard `nn.Linear` layers with TinyQ's special [Custom Quantized Layers](03_custom_quantized_layers_.md).

Here's a simplified look at the process:

1.  **Receive Model and Method:** The `quantize()` method gets your original `model` and the chosen `q_method` (like "w8a32").
2.  **Choose Target Layer:** Based on `q_method`, it decides which special [Custom Quantized Layers](03_custom_quantized_layers_.md) to use for replacement (e.g., `W8A32LinearLayer` for "w8a32").
3.  **Traverse the Model:** It goes through your model's structure, looking for every instance of `nn.Linear`.
4.  **Replace and Quantize:** When it finds an `nn.Linear` layer, it does two key things:
    *   It creates a new instance of the chosen [Custom Quantized Layers](03_custom_quantized_layers_.md) (like `W8A32LinearLayer`).
    *   It copies the original layer's information (like its weights and biases) and performs the actual [Weight Quantization Math](05_weight_quantization_math_.md) to convert the weights into the lower precision format required by the new layer.
    *   It replaces the original `nn.Linear` layer with this new, quantized layer within the model's structure.
5.  **Return Quantized Model:** After going through all relevant layers, the `quantize()` method returns the modified model, which now contains the special quantized layers.

Here's a simplified diagram showing this flow:

```mermaid
sequenceDiagram
    participant User as User Code
    participant Quantizer as tinyq.Quantizer
    participant OriginalModel as Original PyTorch Model
    participant LinearLayer as nn.Linear Layer
    participant QuantizedLayer as TinyQ Custom Layer

    User->Quantizer: quantize(model, "w8a32")
    Quantizer->Quantizer: Determine target layer (e.g., W8A32LinearLayer)
    Quantizer->OriginalModel: Traverse model structure
    Quantizer->OriginalModel: Find a LinearLayer
    Quantizer->LinearLayer: Get weights & biases
    Quantizer->Quantizer: Create QuantizedLayer instance
    Note over Quantizer,QuantizedLayer: Perform Weight Quantization Math
    Quantizer->QuantizedLayer: Load quantized weights & original bias
    Quantizer->OriginalModel: Replace LinearLayer with QuantizedLayer
    OriginalModel-->Quantizer: Continue traversing
    Note over Quantizer: Repeat for all LinearLayers
    Quantizer-->User: Return modified model
```

This replacement process is managed by internal helper functions within `TinyQ`, which we'll explore further in [Model Structure Replacement](04_model_structure_replacement_.md). The specific math for converting weights is covered in [Weight Quantization Math](05_weight_quantization_math_.md), and the details of how the new layers work during inference are in [Quantized Forward Pass Functions](06_quantized_forward_pass_functions_.md).

## A Peek at the Code (`tinyq.py`)

Let's look at the actual `Quantizer` class code in `tinyq.py` to see where this happens.

```python
# From tinyq.py

class Quantizer:
    def __init__(self, model: nn.Module, logger=None):
        """
        Initialize quantizer with a pre-loaded model
        Args:
            model: PyTorch model to quantize
            logger: Main logger instance (optional)
        """
        self.model = model # Stores the model passed by the user
        self.quantized_model = None # Will store the result later
        # ... logging setup ...

    def quantize(self, q_method='w8a32', module_not_to_quantize=None):
        """
        Quantize the model using specified method
        Args:
            q_method: Quantization method ('w8a32' or 'w8a16')
            module_not_to_quantize: List of layer names to skip
        Returns:
            nn.Module: Quantized model
        """
        # ... validation and logging ...

        # Decide which custom layer class to use based on the method
        target_class = W8A32LinearLayer if q_method == "w8a32" else W8A16LinearLayer

        # This function does the actual traversal, replacement, and quantization
        self.quantized_model = replace_linear_with_target_and_quantize(
            self.model,
            target_class,
            self.module_name_to_exclude # Layers we want to skip
        )

        # ... logging and print confirmation ...

        return self.quantized_model

    # ... save_model method below ...
```

As you can see, the `__init__` method is quite simple; it just holds onto the model you give it. The magic happens in the `quantize` method. It selects the appropriate target class (`W8A32LinearLayer` or `W8A16LinearLayer`, which are defined earlier in `tinyq.py` and discussed in [Custom Quantized Layers](03_custom_quantized_layers_.md)), and then calls the `replace_linear_with_target_and_quantize` function. This helper function (explained in [Model Structure Replacement](04_model_structure_replacement_.md)) is responsible for the layer swapping and weight conversion.

## Saving Your Quantized Model

Once you have the `quantized_model`, you'll usually want to save it so you can load and use it later without re-quantizing every time. The `Quantizer` class provides a simple method for this: `save_model()`.

```python
# Continuing from the quantization example

# Save the quantized model's state dictionary
save_path = "./my_quantized_model_weights.pth"
quantizer.save_model(save_path)

print(f"Quantized model saved to {save_path}")
```

This saves the internal state (the quantized weights and any biases/scales) of the new, modified model. Loading and using this saved model is covered in [Model Handling & Utilities](07_model_handling___utilities__.md).

## Conclusion

The `Quantizer` class is the starting point for using TinyQ. You give it a standard PyTorch model and specify a quantization method, and it handles the complex process of transforming the model's layers into an efficient, quantized version ready for deployment or faster inference.

It acts as the conductor, ensuring that standard `nn.Linear` layers are correctly identified, replaced with special [Custom Quantized Layers](03_custom_quantized_layers_.md), and that the necessary [Weight Quantization Math](05_weight_quantization_math_.md) is applied.

In the next chapter, we'll dive deeper into the different [Quantization Methods (W8A32, W8A16)](02_quantization_methods__w8a32__w8a16__.md) that the `Quantizer` can apply, understanding what W8A32 and W8A16 actually mean.

[Next Chapter: Quantization Methods (W8A32, W8A16)](02_quantization_methods__w8a32__w8a16__.md)