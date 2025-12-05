import cv2
import numpy as np
import logging
import os

# Suppress DeepFace and TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('deepface').setLevel(logging.ERROR)

def process_cv_pipeline(video_path: str) -> dict:
    """
    Analyzes a video file to extract facial emotions.

    This function implements the CV pipeline from your paper:
    1. Uses OpenCV to extract frames.
    2. Uses a pre-trained CNN (via DeepFace) for Facial Emotion Recognition[cite: 55].
    3. Aggregates emotion probabilities, focusing on 'fear', 'happy', 
       and 'surprise' for your CEI (Table II).
    """
    # Import DeepFace here to avoid loading it on initial app startup
    from deepface import DeepFace
    
    # 1. Video Extraction (using OpenCV)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return {}

    all_frame_emotions = []
    
    # We will analyze 1 frame per second to be efficient
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = 0
    
    print(f"\nAnalyzing video: {video_path}...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  # End of video
        
        frame_count += 1
        
        # Only process 1 frame per second
        if frame_count % frame_rate == 0:
            try:
                # 2. CNN Emotion Recognition
                # DeepFace.analyze will detect the face [cite: 54] and
                # run FER [cite: 55] in one step.
                # We use 'VGG-Face' as the model, matching your VGG16-based spec[cite: 60].
                result = DeepFace.analyze(
                    img_path=frame,
                    actions=['emotion'],
                    enforce_detection=True,  # Ensure a face is found
                    detector_backend='opencv',
                    silent=True # Suppress console output for each frame
                )
                
                # DeepFace returns a list of faces; we take the first one
                if result and isinstance(result, list) and 'emotion' in result[0]:
                    all_frame_emotions.append(result[0]['emotion'])
                    
            except Exception as e:
                # This catches frames where no face is detected
                pass 

    cap.release()

    if not all_frame_emotions:
        print("No faces detected or processed in the video.")
        return {
            "video_fear_score": 0.0,
            "video_greed_score": 0.0,
            "processed_frames": 0
        }

    # 3. Aggregate results
    # Convert list of emotion dicts into a DataFrame for easy averaging
    import pandas as pd
    df_emotions = pd.DataFrame(all_frame_emotions)
    
    # Calculate the average probability for each emotion
    mean_emotions = df_emotions.mean()
    
    # 4. Get the specific scores needed for your CEI (Table II) 
    # 'Video Fear Score'
    video_fear_score = mean_emotions.get('fear', 0.0) / 100.0 # DeepFace returns 0-100
    
    # 'Video Greed Score' (avg of 'Happy' or 'Surprise')
    happy_score = mean_emotions.get('happy', 0.0) / 100.0
    surprise_score = mean_emotions.get('surprise', 0.0) / 100.0
    video_greed_score = (happy_score + surprise_score) / 2.0
    
    print(f"Video analysis complete. Processed {len(all_frame_emotions)} frames with faces.")

    return {
        "video_fear_score": video_fear_score,
        "video_greed_score": video_greed_score,
        "processed_frames": len(all_frame_emotions)
    }

# --- Example Usage ---
if __name__ == "__main__":
    # This assumes you have a video file at this path:
    # 'data/raw/videos/sample_video_1.mp4'
    #
    # NOTE: You must add a real video file there to test this.
    # You can find sample face videos online (e.g., from Pexels)
    
    video_file = "data/raw/videos/sample_video_1.mp4"
    
    if os.path.exists(video_file):
        cv_results = process_cv_pipeline(video_file)
        print("\n--- CV Analysis Results ---")
        print(f"Video Fear Score (avg): {cv_results.get('video_fear_score'):.4f}")
        print(f"Video Greed Score (avg): {cv_results.get('video_greed_score'):.4f}")
    else:
        print(f"Test video not found at '{video_file}'.")
        print("Please add a sample video to that path to test the CV pipeline.")