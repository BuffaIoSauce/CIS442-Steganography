from PIL import Image
import numpy as np


def embed_sequential(image_path, message, output_path):

    img = Image.open(image_path)
    img = img.convert("RGB")

    rgb_array = np.array(img)
    original_shape = rgb_array.shape

    flattened_array = rgb_array.flatten()
    max_embed = flattened_array.size


    # Convert message into binary bits
    message_bytes = np.frombuffer(
        message.encode("latin-1"), dtype=np.uint8
    )

    binary_message = np.unpackbits(message_bytes)


    if len(binary_message) > max_embed:
        raise ValueError("Message exceeds image capacity")

    # Embed binary message using NumPy
    flattened_array[:len(binary_message)] = (
        flattened_array[:len(binary_message)] & 254
    ) | binary_message

    modified_array = flattened_array.reshape(original_shape)

    stego_image = Image.fromarray(modified_array)
    stego_image.save(output_path)



def extract_sequential(image_path, message_length):

    img = Image.open(image_path)
    img = img.convert("RGB")

    rgb_array = np.array(img)

    flattened_array = rgb_array.flatten()

    total_bits = message_length * 8

    if total_bits < 0 or total_bits > len(flattened_array):
        raise ValueError("Message length is outside image capacity")

    # Extract least significant bits
    binary_message = flattened_array[:total_bits] & 1

    # Convert binary bits back into the original message
    recovered_message = np.packbits(
        binary_message
    ).tobytes().decode("latin-1")

    return recovered_message
