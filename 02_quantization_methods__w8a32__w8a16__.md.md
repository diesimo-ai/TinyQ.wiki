# Chapter 2: Quantization Methods (W8A32, W8A16)

Welcome back to the TinyQ tutorial! In the [previous chapter](01_quantizer_class_.md), we met the `Quantizer` class, your main tool for making models smaller and faster. We learned that you tell the `Quantizer` *which* model to transform and *how* to transform it using a specific **quantization method**.

In this chapter, we'll zoom in on those "how-to" recipes: the specific quantization methods that TinyQ offers, focusing on W8A32 and W8A16.

## Why Different Recipes?

Imagine you're trying to pack a huge amount of items into a small box. You can use different techniques:
*   Maybe you just make some items smaller (like crushing soft things).
*   Maybe you also pack things more tightly together.
*   Maybe you use a mix of techniques.

Model quantization is similar. We want to make the model "smaller" (use less memory) and the calculations "faster" (use less computation). We do this by reducing the precision of the numbers the model uses. But there are different ways to decide *which* numbers to reduce and *how* much to reduce them.

TinyQ provides different "recipes" or **quantization methods** that specify exactly how this precision reduction is applied to your model's key components, mainly the numbers stored in the model ([Weight Quantization Math](05_weight_quantization_math_.md)) and the numbers processed during calculations ([Quantized Forward Pass Functions](06_quantized_forward_pass_functions_.md)).

The two main methods TinyQ currently supports are W8A32 and W8A16.

## Method 1: W8A32 (Weights 8-bit, Activations 32-bit)

This is often the first method people try because it offers a good balance between shrinking the model and keeping accuracy.

*   **W8** (Weights 8-bit): The numbers that the model *learns* (its parameters or "weights") are compressed down to 8 bits.
    *   Original weights are usually stored as 32-bit floating-point numbers (`float32`).
    *   8-bit numbers (`int8`) take up 4 times less memory (32 bits / 8 bits = 4).
    *   Storing weights in 8-bit dramatically reduces the model's size.
    *   TinyQ uses a specific technique called "symmetric per-channel quantization" to do this, which we'll explore in [Weight Quantization Math](05_weight_quantization_math_.md).

*   **A32** (Activations 32-bit): The numbers that flow *through* the model during inference (the intermediate results of calculations, called "activations") are kept at the standard 32-bit floating-point precision (`float32`).
    *   Keeping activations in `float32` means the actual mathematical operations during the forward pass ([Quantized Forward Pass Functions](06_quantized_forward_pass_functions_.md)) might still involve 32-bit numbers, even though the weights started as 8-bit.
    *   This method often requires dequantizing the 8-bit weights back to 32-bit just before the calculation happens, but using clever tricks to still get some speedup or memory benefits depending on the hardware.

**Think of W8A32 like this:** You store your dense instruction manual (weights) using shorter words (8-bit), but you still read and process those instructions using your full comprehension abilities (32-bit activation).

## Method 2: W8A16 (Weights 8-bit, Activations 16-bit)

This method aims for even more efficiency by reducing the precision of both weights and activations.

*   **W8** (Weights 8-bit): Just like in W8A32, the model's weights are compressed to 8 bits (`int8`). The goal is the same: reduce storage size.
    *   The method for quantizing weights to 8-bit can be slightly different than W8A32 (e.g., how scales are calculated), as seen in the `W8A16LinearLayer`'s `quantize` method compared to `linear_q_symmetric_per_channel`.

*   **A16** (Activations 16-bit): The numbers that flow through the model during inference (the "activations") are processed using 16-bit floating-point numbers (`float16` or `bfloat16`, often called "half precision").
    *   16-bit floating-point numbers use half the memory of 32-bit (`float32`).
    *   Calculations using 16-bit numbers can be significantly faster on hardware that supports it (like modern GPUs).
    *   This method typically involves casting the 8-bit weights and the 16-bit input activations to 16-bit for the core multiplication step, keeping the entire computation pipeline in a lower precision.

**Think of W8A16 like this:** You store your instruction manual (weights) using shorter words (8-bit), *and* you read and process those instructions using a slightly simplified form of comprehension (16-bit activation). This might be faster, but occasionally you might miss a tiny detail compared to using full comprehension.

## Comparing W8A32 and W8A16

Here's a simple comparison:

| Feature           | W8A32 (Weights 8-bit, Activations 32-bit) | W8A16 (Weights 8-bit, Activations 16-bit) |
| :---------------- | :---------------------------------------- | :---------------------------------------- |
| **Weight Precision** | 8-bit (`int8`)                            | 8-bit (`int8`)                            |
| **Activation Precision** | 32-bit (`float32`)                        | 16-bit (`float16`/`bfloat16`)             |
| **Model Size Reduction** | Significant (due to 8-bit weights)      | Significant (due to 8-bit weights)        |
| **Activation Memory** | Standard (32-bit)                         | Reduced (16-bit)                          |
| **Potential Speedup** | Depends on hardware; mainly from 8-bit weight handling | Significant (if hardware supports 16-bit math) |
| **Potential Accuracy Impact** | Generally less impact                     | Potentially more impact                   |

Choosing between them often involves a **trade-off**: W8A32 usually provides a good model size reduction with minimal accuracy loss, while W8A16 offers further memory and speed improvements but might sometimes affect the model's output accuracy more noticeably.

## How TinyQ Uses These Methods

As we saw in Chapter 1, the `Quantizer` class's `quantize()` method takes a `q_method` argument. This is where you tell TinyQ which recipe to use!

You simply pass the string name of the method:

```python
from tinyq import Quantizer
from utils import load_model
import torch

# ... (load model as shown in Chapter 1) ...
model, tokenizer = load_model(...) 

quantizer = Quantizer(model)

# Option 1: Use the W8A32 method
print("Quantizing with W8A32...")
quantized_model_w8a32 = quantizer.quantize(q_method="w8a32")
print("W8A32 quantization complete.")

# Option 2: Use the W8A16 method
# To demonstrate, let's re-load the original model or use a copy
model_for_w8a16, _ = load_model(...) # Load original model again or use a copy
quantizer_w8a16 = Quantizer(model_for_w8a16) # New quantizer instance

print("\nQuantizing with W8A16...")
quantized_model_w8a16 = quantizer_w8a16.quantize(q_method="w8a16")
print("W8A16 quantization complete.")
```

By changing the `q_method` string, you instruct the `Quantizer` to prepare the model according to that specific method's rules.

## What Happens When You Choose a Method?

Behind the scenes, the `Quantizer` acts on your choice. Based on the `q_method` string ("w8a32" or "w8a16"), it decides which type of special [Custom Quantized Layers](03_custom_quantized_layers_.md) it will use to replace the standard `nn.Linear` layers in your model.

From `tinyq.py` (as seen in Chapter 1):

```python
# Inside the Quantizer.quantize method in tinyq.py

def quantize(self, q_method='w8a32', module_not_to_quantize=None):
    # ... validation and logging ...

    # This line chooses the special layer class!
    target_class = W8A32LinearLayer if q_method == "w8a32" else W8A16LinearLayer

    # This function does the replacement using the chosen class
    self.quantized_model = replace_linear_with_target_and_quantize(
        self.model,
        target_class, # The chosen class is passed here
        self.module_name_to_exclude
    )

    # ... rest of the method ...
    return self.quantized_model
```

This simple `if/else` statement is where the method name dictates the process. If you say `"w8a32"`, the `Quantizer` prepares to use `W8A32LinearLayer`. If you say `"w8a16"`, it prepares to use `W8A16LinearLayer`.

The `replace_linear_with_target_and_quantize` function (which we'll cover in [Model Structure Replacement](04_model_structure_replacement_.md)) then goes through the model, and for each `nn.Linear` layer it finds, it:

1.  Creates an instance of the `target_class` (either `W8A32LinearLayer` or `W8A16LinearLayer`).
2.  Uses that new layer's specific `quantize()` method to convert the original layer's `float32` weights into the new 8-bit format and calculate necessary scales ([Weight Quantization Math](05_weight_quantization_math_.md)).
3.  Places the new, special layer into the model's structure.

The method name ultimately controls which special layer type is used, and that layer type determines the exact [Weight Quantization Math](05_weight_quantization_math_.md) (within its `quantize` method) and the [Quantized Forward Pass Functions](06_quantized_forward_pass_functions_.md) (within its `forward` method) that will be used.

Here's a simplified flow diagram showing the `Quantizer` reacting to your chosen method:

```mermaid
sequenceDiagram
    participant User as User Code
    participant Quantizer as tinyq.Quantizer
    participant ReplaceFunc as replace_linear_with_target_and_quantize
    participant LinearLayer as nn.Linear Layer
    participant W8A32Layer as W8A32LinearLayer
    participant W8A16Layer as W8A16LinearLayer

    User->Quantizer: quantize(model, q_method="w8a32")
    Quantizer->Quantizer: Check q_method value
    Quantizer->Quantizer: Set target_class = W8A32LinearLayer
    Quantizer->ReplaceFunc: Start replacing layers<br/>using W8A32LinearLayer
    Note over ReplaceFunc: Traverse model, find LinearLayers
    ReplaceFunc->LinearLayer: Get weights/bias
    ReplaceFunc->W8A32Layer: Create instance
    ReplaceFunc->W8A32Layer: Call quantize() on weights
    ReplaceFunc->ReplaceFunc: Replace LinearLayer with W8A32Layer
    ReplaceFunc-->Quantizer: Finished replacement
    Quantizer-->User: Return quantized model (W8A32)

    rect rgba(0, 0, 255, .1)
    Note over User: Later...
    User->Quantizer: quantize(model, q_method="w8a16")
    Quantizer->Quantizer: Check q_method value
    Quantizer->Quantizer: Set target_class = W8A16LinearLayer
    Quantizer->ReplaceFunc: Start replacing layers<br/>using W8A16LinearLayer
    Note over ReplaceFunc: Traverse model, find LinearLayers
    ReplaceFunc->LinearLayer: Get weights/bias
    ReplaceFunc->W8A16Layer: Create instance
    ReplaceFunc->W8A16Layer: Call quantize() on weights
    ReplaceFunc->ReplaceFunc: Replace LinearLayer with W8A16Layer
    ReplaceFunc-->Quantizer: Finished replacement
    end
    Quantizer-->User: Return quantized model (W8A16)
```

## Conclusion

TinyQ's W8A32 and W8A16 methods are specific strategies for reducing the precision of your model's numbers. W8A32 focuses on quantizing weights to 8 bits while keeping activations at 32 bits, offering good size reduction and generally preserving accuracy. W8A16 quantizes weights to 8 bits and also reduces activations to 16 bits, potentially offering greater speed and memory savings, though with a higher chance of accuracy impact.

You choose the method by simply passing `"w8a32"` or `"w8a16"` to the `Quantizer`'s `quantize()` method. TinyQ then uses this choice to select the appropriate internal components, primarily the specialized [Custom Quantized Layers](03_custom_quantized_layers_.md) that handle the lower precision numbers and calculations.

In the next chapter, we'll look closely at these [Custom Quantized Layers](03_custom_quantized_layers_.md) and see how they are defined to work with these lower-precision numbers.

[Next Chapter: Custom Quantized Layers](03_custom_quantized_layers_.md)