from flask import Flask, request, render_template_string, send_file, make_response
import cv2
import numpy as np
import base64
import pandas as pd
from flask import redirect, url_for
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage
import seaborn as sns
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import tempfile
import os
from datetime import datetime
import zipfile
from io import BytesIO

# ---------------- App Init ----------------
app = Flask(__name__)

with open("index.html", "r") as f:
    HTML_PAGE = f.read()

# ---------------- Utility Functions ----------------
def img_to_base64(img):
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")

def resize_with_aspect_ratio(img, target_height=400):
    """Resize image while maintaining aspect ratio"""
    if img is None or img.size == 0:
        return img
    
    aspect_ratio = img.shape[1] / img.shape[0]
    target_width = int(target_height * aspect_ratio)
    return cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)

def image_stats(img):
    return {
        "mean": round(float(np.mean(img)), 2),
        "std": round(float(np.std(img)), 2),
        "min": int(np.min(img)),
        "max": int(np.max(img)),
    }

def calculate_psnr(original, enhanced):
    mse = np.mean((original.flatten() - enhanced.flatten()) ** 2)
    if mse == 0:
        return 100
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return round(psnr, 2)

def calculate_ssim(original, enhanced):
    # Simple SSIM implementation
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    original = original.astype(np.float64)
    enhanced = enhanced.astype(np.float64)
    
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    
    mu1 = cv2.filter2D(original, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(enhanced, -1, window)[5:-5, 5:-5]
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = cv2.filter2D(original ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(enhanced ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(original * enhanced, -1, window)[5:-5, 5:-5] - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return round(np.mean(ssim_map), 3)

def calculate_mse(original, enhanced):
    mse = np.mean((original.flatten() - enhanced.flatten()) ** 2)
    return round(mse, 2)

def calculate_cnr(img, segmented):
    # Calculate CNR: (mean_object - mean_background) / std_background
    background = img[segmented == 0]
    foreground = img[segmented == 255]
    
    if len(background) == 0 or len(foreground) == 0:
        return 0
    
    mean_background = np.mean(background)
    mean_foreground = np.mean(foreground)
    std_background = np.std(background)
    
    if std_background == 0:
        return 0
    
    cnr = abs(mean_foreground - mean_background) / std_background
    return round(cnr, 3)

def create_histogram_comparison(original, enhanced):
    """Create histogram comparison plot"""
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(original.flatten(), bins=50, alpha=0.7, color='blue', label='Original', density=True)
    plt.title('Original Image Histogram')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(enhanced.flatten(), bins=50, alpha=0.7, color='green', label='Enhanced', density=True)
    plt.title('Enhanced Image Histogram')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save to bytes
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    
    # Convert to base64
    hist_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    
    return hist_base64

def create_quality_metrics_chart(metrics):
    """Create bar chart for quality metrics"""
    labels = ['PSNR', 'SSIM', 'CII', 'CNR']
    values = [metrics['psnr'], metrics['ssim'], metrics['cii'], metrics['cnr']]
    
    # Normalize for better visualization
    normalized_values = []
    for i, val in enumerate(values):
        if labels[i] == 'PSNR':
            normalized_values.append(val / 50)  # PSNR up to 50 dB
        elif labels[i] == 'SSIM':
            normalized_values.append(val)  # SSIM is already 0-1
        elif labels[i] == 'CII':
            normalized_values.append(min(val, 3) / 3)  # Cap CII at 3
        elif labels[i] == 'CNR':
            normalized_values.append(min(val, 5) / 5)  # Cap CNR at 5
    
    plt.figure(figsize=(8, 4))
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    bars = plt.bar(labels, normalized_values, color=colors, alpha=0.8)
    
    # Add value labels on bars
    for bar, value, norm_value in zip(bars, values, normalized_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Image Quality Metrics (Normalized)')
    plt.ylabel('Normalized Score')
    plt.ylim(0, 1.1)
    plt.grid(True, alpha=0.3, axis='y')
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    
    chart_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    
    return chart_base64

def generate_pdf_report(results, filename="xray_report.pdf"):
    """Generate PDF report with all metrics and images"""
    
    # Create temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
    pdf_path = temp_file.name
    temp_file.close()
    
    doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=24,
        spaceAfter=30,
        textColor=colors.HexColor('#2c3e50')
    )
    story.append(Paragraph("X-Ray Image Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Date and Info
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"Generated on: {date_str}", styles["Normal"]))
    story.append(Spacer(1, 30))
    
    # Processing Summary
    story.append(Paragraph("Processing Summary", styles["Heading2"]))
    summary_data = [
        ["Metric", "Value"],
        ["Original Mean Intensity", f"{results['stats_original']['mean']}"],
        ["Enhanced Mean Intensity", f"{results['stats_enhanced']['mean']}"],
        ["Original Std Deviation", f"{results['stats_original']['std']}"],
        ["Enhanced Std Deviation", f"{results['stats_enhanced']['std']}"],
        ["Contrast Improvement Index", f"{results['cii']}"],
        ["Bone Density Proxy", f"{results['bone_density']}"],
    ]
    
    summary_table = Table(summary_data, colWidths=[3*inch, 2*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')]),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 30))
    
    # Quality Metrics
    story.append(Paragraph("Quality Metrics", styles["Heading2"]))
    quality_data = [
        ["Metric", "Value", "Interpretation"],
        ["PSNR (Peak SNR)", f"{results['psnr']} dB", "Higher is better (typically > 30dB is good)"],
        ["SSIM (Structural Similarity)", f"{results['ssim']}", "Range 0-1, closer to 1 is better"],
        ["MSE (Mean Squared Error)", f"{results['mse']}", "Lower is better"],
        ["CNR (Contrast-to-Noise)", f"{results['cnr']}", "Higher indicates better contrast"],
    ]
    
    quality_table = Table(quality_data, colWidths=[2*inch, 1.5*inch, 3*inch])
    quality_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2ecc71')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
    ]))
    story.append(quality_table)
    story.append(Spacer(1, 40))
    
    # Build PDF
    doc.build(story)
    
    return pdf_path

# ---------------- Image Processing Functions ----------------
def apply_clahe(gray):
    """Original CLAHE function"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)

def remove_noise_gaussian(img):
    """Original Gaussian noise removal"""
    return cv2.GaussianBlur(img, (5, 5), 1)

def remove_noise_median(img):
    """NEW: Median filter noise removal (better for salt & pepper noise)"""
    return cv2.medianBlur(img, 5)

def segment_image_otsu(img):
    """Original Otsu segmentation"""
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

# ---------------- Main Processing Pipeline ----------------
def process_xray(image_bytes):
    np_img = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError("Could not decode image")
    
    # Store original for downloads
    original_img = img.copy()
    
    # Resize for display if too large
    if img.shape[0] > 800 or img.shape[1] > 800:
        display_img = resize_with_aspect_ratio(img, 500)
    else:
        display_img = img.copy()
    
    # Apply CLAHE enhancement
    clahe_img = apply_clahe(img)
    
    # Apply different noise removal techniques
    gaussian_img = remove_noise_gaussian(clahe_img)
    median_img = remove_noise_median(clahe_img)
    
    # Apply different segmentation techniques on Gaussian filtered image
    segmented_otsu = segment_image_otsu(gaussian_img)
    
    # Resize processed images for display
    if img.shape[0] > 800 or img.shape[1] > 800:
        clahe_display = resize_with_aspect_ratio(clahe_img, 500)
        gaussian_display = resize_with_aspect_ratio(gaussian_img, 500)
        median_display = resize_with_aspect_ratio(median_img, 500)
        segmented_otsu_display = resize_with_aspect_ratio(segmented_otsu, 500)

    else:
        clahe_display = clahe_img.copy()
        gaussian_display = gaussian_img.copy()
        median_display = median_img.copy()
        segmented_otsu_display = segmented_otsu.copy()

    
    # ---------------- Data Science Analytics ----------------
    
    # Basic stats
    contrast_original = np.std(img)
    contrast_enhanced = np.std(clahe_img)
    cii = round(float(contrast_enhanced / contrast_original), 3)
    
    # Bone density proxy (using Otsu segmentation)
    bone_region = img[segmented_otsu == 255]
    bone_density = round(float(np.mean(bone_region)), 2) if len(bone_region) > 0 else 0
    
    # Quality Metrics
    psnr_val = calculate_psnr(img, clahe_img)
    ssim_val = calculate_ssim(img, clahe_img)
    mse_val = calculate_mse(img, clahe_img)
    cnr_val = calculate_cnr(img, segmented_otsu)
    
    # Noise removal comparison
    noise_levels = {
        "Gaussian": round(float(np.std(gaussian_img - clahe_img)), 2),
        "Median": round(float(np.std(median_img - clahe_img)), 2),
    }
    
    # Segmentation quality comparison
# Segmentation quality comparison
    segmentation_metrics = []
    # Keep only Otsu:
    segmented_img = segmented_otsu
    if np.sum(segmented_img == 255) > 0:
        region_count = len(cv2.findContours(segmented_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
        area_percentage = np.sum(segmented_img == 255) / segmented_img.size * 100
    else:
        region_count = 0
        area_percentage = 0

    segmentation_metrics.append({
        "Method": "Otsu",
        "Regions": region_count,
        "Area %": round(area_percentage, 1)
    })
    
    # Create histogram comparison
    hist_comparison = create_histogram_comparison(img, clahe_img)
    
    # Create quality metrics chart
    quality_metrics = {
        'psnr': psnr_val,
        'ssim': ssim_val,
        'cii': cii,
        'cnr': cnr_val
    }
    metrics_chart = create_quality_metrics_chart(quality_metrics)
    
    return {
        # Display images (resized)
        "original": display_img,
        "clahe": clahe_display,
        "gaussian": gaussian_display,
        "median": median_display,
        "segmented_otsu": segmented_otsu_display,

        
        # Full size images for download
        "original_full": original_img,
        "clahe_full": clahe_img,
        "gaussian_full": gaussian_img,
        "median_full": median_img,
        "segmented_otsu_full": segmented_otsu,
        
        # Stats and metrics
        "stats_original": image_stats(img),
        "stats_enhanced": image_stats(clahe_img),
        "cii": cii,
        "bone_density": bone_density,
        "psnr": psnr_val,
        "ssim": ssim_val,
        "mse": mse_val,
        "cnr": cnr_val,
        "noise_levels": noise_levels,
        "segmentation_metrics": segmentation_metrics,
        "hist_comparison": hist_comparison,
        "metrics_chart": metrics_chart,
    }

# ---------------- Routes ----------------
@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

@app.route("/process", methods=["GET"])
def process_get():
    return redirect(url_for("home"))

@app.route("/process", methods=["POST"])
def process():
    file = request.files["xray"]
    image_bytes = file.read()
    
    try:
        result = process_xray(image_bytes)
        
        # Store images in config for download
        app.config['LAST_RESULT'] = result
        
        return render_template_string(
            HTML_PAGE,
            original=img_to_base64(result["original"]),
            enhanced=img_to_base64(result["clahe"]),
            gaussian=img_to_base64(result["gaussian"]),
            median=img_to_base64(result["median"]),
            segmented_otsu=img_to_base64(result["segmented_otsu"]),
            stats_original=result["stats_original"],
            stats_enhanced=result["stats_enhanced"],
            cii=result["cii"],
            bone_density=result["bone_density"],
            psnr=result["psnr"],
            ssim=result["ssim"],
            mse=result["mse"],
            cnr=result["cnr"],
            noise_levels=result["noise_levels"],
            segmentation_metrics=result["segmentation_metrics"],
            hist_comparison=result["hist_comparison"],
            metrics_chart=result["metrics_chart"],
        )
    except Exception as e:
        return f"Error processing image: {str(e)}", 400

@app.route("/download/<image_type>")
def download_image(image_type):
    if 'LAST_RESULT' not in app.config:
        return "No image to download", 404
    
    result = app.config['LAST_RESULT']
    
    # Map image types to their full-size versions
    image_map = {
        "original": ("original_full", "original_xray.png"),
        "enhanced": ("clahe_full", "enhanced_clahe.png"),
        "gaussian": ("gaussian_full", "gaussian_filtered.png"),
        "median": ("median_full", "median_filtered.png"),
        "otsu": ("segmented_otsu_full", "segmented_otsu.png"),
    }
    
    if image_type not in image_map:
        return "Invalid image type", 400
    
    key, filename = image_map[image_type]
    img = result[key]
    
    # Convert image to bytes
    _, buffer = cv2.imencode('.png', img)
    img_bytes = buffer.tobytes()
    
    response = make_response(img_bytes)
    response.headers.set('Content-Type', 'image/png')
    response.headers.set('Content-Disposition', 'attachment', filename=filename)
    
    return response

@app.route("/download_pdf")
def download_pdf():
    if 'LAST_RESULT' not in app.config:
        return "No results to generate PDF", 404
    
    result = app.config['LAST_RESULT']
    
    try:
        pdf_path = generate_pdf_report(result)
        
        with open(pdf_path, 'rb') as f:
            pdf_bytes = f.read()
        
        # Clean up temp file
        os.unlink(pdf_path)
        
        response = make_response(pdf_bytes)
        response.headers.set('Content-Type', 'application/pdf')
        response.headers.set('Content-Disposition', 'attachment', filename="xray_analysis_report.pdf")
        
        return response
    except Exception as e:
        return f"Error generating PDF: {str(e)}", 500

@app.route("/download_all")
def download_all():
    if 'LAST_RESULT' not in app.config:
        return "No images to download", 404
    
    result = app.config['LAST_RESULT']
    
    # Create a zip file with all images
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add each image to zip
        images = [
            ("original.png", result["original_full"]),
            ("enhanced_clahe.png", result["clahe_full"]),
            ("gaussian_filtered.png", result["gaussian_full"]),
            ("median_filtered.png", result["median_full"]),
            ("segmented_otsu.png", result["segmented_otsu_full"]),
        ]
        
        for filename, img in images:
            _, buffer = cv2.imencode('.png', img)
            zip_file.writestr(filename, buffer.tobytes())
    
    zip_buffer.seek(0)
    
    response = make_response(zip_buffer.getvalue())
    response.headers.set('Content-Type', 'application/zip')
    response.headers.set('Content-Disposition', 'attachment', filename="all_processed_images.zip")
    
    return response

# ---------------- Run ----------------
if __name__ == "__main__":
    app.secret_key = 'xray-processing-secret-key-2024'
    app.config['SESSION_TYPE'] = 'filesystem'
    app.run(debug=True, port=5000)