import cv2
import numpy as np
import sys
import os

def resize_image(img, max_dimension=1200):
    """Resize image while maintaining aspect ratio to prevent display issues"""
    h, w = img.shape[:2]
    if max(h, w) > max_dimension:
        if h > w:
            new_h = max_dimension
            new_w = int(w * (max_dimension / h))
        else:
            new_w = max_dimension
            new_h = int(h * (max_dimension / w))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    return img

def increase_saturation(img, scale=1.4):
    """Enhanced saturation increase with better color handling"""
    # Convert to HSV for better saturation control
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= scale  # Increase saturation channel
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    
    # Also slightly increase value (brightness) for that magical glow
    hsv[..., 2] = np.clip(hsv[..., 2] * 1.1, 0, 255)
    
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def warm_tone(img, intensity=1.2):
    """Apply warm, golden tone characteristic of Ghibli films"""
    # Convert to LAB color space for better color manipulation
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    
    # Adjust the A and B channels for warmth
    lab[..., 1] += 5 * intensity   # More red/magenta
    lab[..., 2] += 8 * intensity   # More yellow
    
    lab = np.clip(lab, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

def soft_glow(img, blur_ksize=(51, 51), alpha=0.25):
    """Create soft, dreamy glow effect"""
    # Multiple blur passes for smoother glow
    blurred = cv2.GaussianBlur(img, blur_ksize, 0)
    blurred = cv2.GaussianBlur(blurred, (31, 31), 0)
    
    return cv2.addWeighted(img, 1 - alpha, blurred, alpha, 0)

def cartoon_effect(img, num_down=2, num_bilateral=7):
    """Apply cartoon/anime-like effect using edge-preserving filters"""
    # Downsample image
    img_small = img.copy()
    for _ in range(num_down):
        img_small = cv2.pyrDown(img_small)
    
    # Apply bilateral filter multiple times for cartoon effect
    for _ in range(num_bilateral):
        img_small = cv2.bilateralFilter(img_small, d=9, sigmaColor=9, sigmaSpace=7)
    
    # Upsample back to original size
    for _ in range(num_down):
        img_small = cv2.pyrUp(img_small)
    
    # Resize to match original dimensions exactly
    h, w = img.shape[:2]
    img_small = cv2.resize(img_small, (w, h))
    
    return img_small

def enhance_edges(img, line_size=7, blur_value=7):
    """Create clean edges typical of animation"""
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Create edge mask
    gray_blur = cv2.medianBlur(gray, blur_value)
    edges = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                  cv2.THRESH_BINARY, line_size, blur_value)
    
    # Convert back to 3-channel
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    
    # Combine with original image
    return cv2.bitwise_and(img, edges)

def color_quantization(img, k=8):
    """Reduce colors to create more stylized look"""
    # Reshape image to be a list of pixels
    data = img.reshape((-1, 3)).astype(np.float32)
    
    # Apply K-means clustering
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    # Convert back to original shape
    centers = np.uint8(centers)
    quantized = centers[labels.flatten()]
    quantized = quantized.reshape(img.shape)
    
    return quantized

def ghibli_effect(img, style='balanced'):
    """
    Apply Ghibli-style effect with different style options
    
    Styles:
    - 'soft': Softer, more dreamy effect
    - 'vibrant': More saturated and warm
    - 'balanced': Balance between soft and vibrant (default)
    - 'cartoon': More anime/cartoon-like
    """
    print(f"Applying {style} Ghibli effect...")
    
    # Resize if too large to prevent display issues
    processed = resize_image(img.copy())
    
    if style == 'cartoon':
        # More stylized cartoon approach
        processed = cartoon_effect(processed, num_down=2, num_bilateral=5)
        processed = color_quantization(processed, k=6)
        processed = increase_saturation(processed, scale=1.6)
        processed = warm_tone(processed, intensity=1.3)
        processed = soft_glow(processed, blur_ksize=(41, 41), alpha=0.2)
        
    elif style == 'soft':
        # Softer, more dreamy
        processed = cv2.bilateralFilter(processed, d=15, sigmaColor=80, sigmaSpace=80)
        processed = increase_saturation(processed, scale=1.2)
        processed = warm_tone(processed, intensity=0.8)
        processed = soft_glow(processed, blur_ksize=(71, 71), alpha=0.4)
        
    elif style == 'vibrant':
        # More saturated and warm
        processed = cartoon_effect(processed, num_down=1, num_bilateral=3)
        processed = increase_saturation(processed, scale=1.8)
        processed = warm_tone(processed, intensity=1.5)
        processed = soft_glow(processed, blur_ksize=(31, 31), alpha=0.15)
        
    else:  # balanced (default)
        # Balanced approach
        processed = cartoon_effect(processed, num_down=1, num_bilateral=4)
        processed = increase_saturation(processed, scale=1.4)
        processed = warm_tone(processed, intensity=1.1)
        processed = soft_glow(processed, blur_ksize=(51, 51), alpha=0.25)
    
    # Final brightness and contrast adjustment
    processed = cv2.convertScaleAbs(processed, alpha=1.05, beta=5)
    
    return processed

def display_images(original, processed, window_name="Ghibli Effect"):
    """Display original and processed images side by side"""
    # Resize both images to same height for comparison
    h1, w1 = original.shape[:2]
    h2, w2 = processed.shape[:2]
    
    # Make them same height
    if h1 != h2:
        if h1 > h2:
            processed = cv2.resize(processed, (int(w2 * h1/h2), h1))
        else:
            original = cv2.resize(original, (int(w1 * h2/h1), h2))
    
    # Create side-by-side comparison
    comparison = np.hstack([original, processed])
    
    # Resize if too large for screen
    comparison = resize_image(comparison, max_dimension=1400)
    
    cv2.imshow(window_name, comparison)
    print("Press any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def save_result(img, original_path, style='balanced'):
    """Save the processed image"""
    # Create output filename
    base_name = os.path.splitext(os.path.basename(original_path))[0]
    output_path = f"{base_name}_ghibli_{style}.jpg"
    
    # Save with high quality
    cv2.imwrite(output_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved result to: {output_path}")

def main():
    # Command line argument handling
    if len(sys.argv) < 2:
        print("Usage: python script.py <image_path> [style]")
        print("Styles: soft, vibrant, balanced (default), cartoon")
        sys.exit(1)
    
    img_path = sys.argv[1]
    style = sys.argv[2] if len(sys.argv) > 2 else 'balanced'
    
    if style not in ['soft', 'vibrant', 'balanced', 'cartoon']:
        print("Invalid style. Using 'balanced' instead.")
        style = 'balanced'
    
    # Load image
    print(f"Loading image: {img_path}")
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image: {img_path}")
        print("Make sure the file path is correct and the image format is supported.")
        sys.exit(1)
    
    print(f"Original image shape: {img.shape}")
    
    # Apply effect
    ghibli_img = ghibli_effect(img, style=style)
    
    # Display results
    original_resized = resize_image(img.copy())
    display_images(original_resized, ghibli_img, f"Original vs Ghibli ({style})")
    
    # Ask if user wants to save
    try:
        save_choice = input("Save the result? (y/n): ").lower().strip()
        if save_choice in ['y', 'yes']:
            save_result(ghibli_img, img_path, style)
    except KeyboardInterrupt:
        print("\nExiting...")

if __name__ == "__main__":
    main()
