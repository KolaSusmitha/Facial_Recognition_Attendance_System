import face_recognition
import numpy as np

def load_encoding_from_image(path: str):
    """
    Load a face encoding from an image. Returns None if no face found.
    """
    img = face_recognition.load_image_file(path)
    encs = face_recognition.face_encodings(img)
    if len(encs) == 0:
        return None
    return encs[0]

def match_face(rgb_frame, known_encodings, tolerance: float = 0.5):
    """
    Given an RGB frame and a list of known_encodings, find faces in the frame, compute distances,
    and return a list of tuples: (top, right, bottom, left, is_match, min_distance)
    """
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    results = []
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        if not known_encodings:
            results.append((top, right, bottom, left, False, 1.0))
            continue

        distances = face_recognition.face_distance(known_encodings, face_encoding)
        best_idx = int(np.argmin(distances))
        best_dist = float(distances[best_idx])
        is_match = best_dist <= tolerance
        results.append((top, right, bottom, left, is_match, best_dist))
    return results

def detect_faces(rgb_frame):
    """
    Detect all faces in a frame and return their encodings.
    Input: RGB frame
    Output: list of face encodings
    """
    face_locations = face_recognition.face_locations(rgb_frame)
    return face_recognition.face_encodings(rgb_frame, face_locations)
