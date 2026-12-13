from PIL import Image
import numpy as np
import hashlib


def generate_positions(password, capacity):

    password_hash = hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()

    seed = int(password_hash, 16)

    rng = np.random.default_rng(seed)

    positions = rng.permutation(capacity)

    return positions


def embed_password(image_path, message, output_path, password):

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

    # Generate password-derived positions
    positions = generate_positions(password, max_embed)

    selected_positions = positions[:len(binary_message)]

    # Embed binary message using NumPy
    flattened_array[selected_positions] = (
        flattened_array[selected_positions] & 254
    ) | binary_message

    modified_array = flattened_array.reshape(original_shape)

    stego_image = Image.fromarray(modified_array)
    stego_image.save(output_path)



def extract_password(image_path, message_length, password):

    img = Image.open(image_path)
    img = img.convert("RGB")

    rgb_array = np.array(img)

    flattened_array = rgb_array.flatten()

    total_bits = message_length * 8

    if total_bits < 0 or total_bits > len(flattened_array):
        raise ValueError("Message length is outside image capacity")

    # Regenerate password-derived positions
    positions = generate_positions(
        password, flattened_array.size
    )

    selected_positions = positions[:total_bits]

    # Extract least significant bits
    binary_message = flattened_array[selected_positions] & 1

    # Reconstruct original message
    recovered_message = np.packbits(
        binary_message
    ).tobytes().decode("latin-1")

    return recovered_message
