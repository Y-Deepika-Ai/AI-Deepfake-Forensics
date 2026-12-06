import cv2
import numpy as np
import torch


IMAGE_SIZE = 160
FRAMES_PER_VIDEO = 8

MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32
).view(1, 3, 1, 1)


def extract_video_frames(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("The video contains no readable frames.")

    indices = np.linspace(
        0,
        max(0, total_frames - 1),
        FRAMES_PER_VIDEO
    ).astype(int)

    frames = []
    last_good = None

    for index in indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()

        if success and frame is not None:

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_AREA
            )

            last_good = frame.copy()

        elif last_good is not None:

            frame = last_good.copy()

        else:

            # Try to obtain the first readable frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = cap.read()

            if not success or frame is None:
                cap.release()
                raise ValueError("Could not decode video frames.")

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_AREA
            )

            last_good = frame.copy()

        frames.append(frame)

    cap.release()

    while len(frames) < FRAMES_PER_VIDEO:
        frames.append(frames[-1].copy())

    frames = np.stack(frames[:FRAMES_PER_VIDEO])

    tensor = torch.from_numpy(frames).float() / 255.0

    # T,H,W,C -> T,C,H,W
    tensor = tensor.permute(0, 3, 1, 2)

    tensor = (tensor - MEAN) / STD

    # Add batch dimension: 1,T,C,H,W
    return tensor.unsqueeze(0)
