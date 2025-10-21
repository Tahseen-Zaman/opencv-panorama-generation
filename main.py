import cv2
import os


def stitch_folder(folder_path, output_path):
    images = []
    for img_name in sorted(os.listdir(folder_path)):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            images.append(img)
        else:
            print(f"Could not load image: {img_path}")
    if len(images) < 2:
        print(f"Not enough images in {folder_path} to stitch.")
        return

    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    """
    stitcher.setPanoConfidenceThresh(##)
    The Stitcher internally computes a confidence score after estimating camera parameters (rotations, translations, etc.) between images.
    That score measures how consistent and reliable the homographies (image alignments) are.
    
    setWaveCorrection(#Boolean#)
    controls wave distortion correction of the camera rotation estimates.

    setSeamEstimationResol(##)
    This sets the resolution (scale factor) for the image pyramid used during seam estimation.
    The seam estimation process doesn’t run on the full-size images (too slow). Instead, it uses a downscaled version — and this parameter controls that downscale ratio.
    """
    stitcher.setPanoConfidenceThresh(0.8)
    stitcher.setWaveCorrection(True)
    stitcher.setSeamEstimationResol(0.6)
    status, stitched = stitcher.stitch(images)

    if status == cv2.Stitcher_OK:
        cv2.imwrite(output_path, stitched)
        print(f"Saved panorama: {output_path}")
    else:
        print(f"Stitching failed for {folder_path}. Status code: {status}")


def batch_stitch(main_folder):
    for folder in os.listdir(main_folder):
        folder_path = os.path.join(main_folder, folder)
        if os.path.isdir(folder_path):
            output_path = os.path.join(main_folder, f"stitched_{folder}.jpg")
            stitch_folder(folder_path, output_path)


if __name__ == "__main__":
    batch_stitch("images")
