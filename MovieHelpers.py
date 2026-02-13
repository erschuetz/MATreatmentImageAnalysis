import numpy as np

def saveImagesInList(listOfImageArrays, listOfImagePaths):
    """
    Save a list of image arrays to specified output paths.

    Parameters:
        listOfImageArrays (list of np.array): List of image arrays to be saved.
        listOfImagePaths (list of str): List of output paths for saving each image.
    """
    import os
    import skimage.io as io
    
    # Make sure the number of image arrays matches the number of output paths
    if len(listOfImageArrays) != len(listOfImagePaths):
        raise ValueError("Number of image arrays must match the number of output paths.")

    # Iterate over the list of image arrays and output paths simultaneously
    for image_array, output_path in zip(listOfImageArrays, listOfImagePaths):
        # Create the directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Save the image array to the output path
        io.imsave(output_path, image_array)
        
def ImagePathListToMovie(image_paths, output_path, fps = 5, bitrate='5000k', quality='2'):
    """
    Creates a video from a list of images represented as numpy arrays.

    Parameters:
        image_paths (list of image paths): List of image paths Path objects.
        fps (int): Frames per second for the video.
        output_path (str): Path to save the output video file.
        bitrate (str): Video bitrate. Higher= higher quality
        quality (str): Video quality. lower value = higher quality
    """
    from moviepy.editor import ImageSequenceClip
    
    #return the paths back to string (because ImageSequenceClip is stupid)
    image_paths_str = [str(image) for image in image_paths]
    
    # Create a video clip from the list of paths
    clip = ImageSequenceClip(image_paths_str, fps=fps)
    
    # Write the video file to the specified path
    clip.write_videofile(f"{output_path}.avi", codec='mpeg4', bitrate=bitrate, ffmpeg_params=['-qscale:v', quality])
        
def ImageListToMovie(images,output_path,fps = 5, bitrate='5000k', quality='2'):
    """
    Creates a video from a list of images represented as numpy arrays.

    Parameters:
        images (list of np.array): List of images as numpy arrays.
        fps (int): Frames per second for the video.
        output_path (str): Path to save the output video file.
        bitrate (str): Video bitrate. Higher= higher quality
        quality (str): Video quality. lower value = higher quality
    """
    from moviepy.editor import ImageSequenceClip
    
    if images[0].ndim == 2:  # Grayscale image (because we can't handle zthat, apparently.)
        for i in np.arange(len(images)):    
            images[i] = np.stack((images[i],) * 3, axis=-1)  # Convert to RGB by duplicating the grayscale values
    
    # Create a video clip from the list of numpy arrays
    clip = ImageSequenceClip(images, fps=fps)
    
    # Write the video file to the specified path
    clip.write_videofile(f"{output_path}.avi", codec='mpeg4', bitrate=bitrate, ffmpeg_params=['-qscale:v', quality])
    
def findSubfolders(mainDirectory):
    """
    finds all subfolders within this directory, writes them all
    into a list (but will ignore one folder named 'other', if it exists)

    Parameters:
        mainDirectory (str or path object): name of the directory to be searched for other directories.

    Returns:
        list of path objects: List of paths to other directories with timestamps.
    """
    import os

    subfolders = [os.path.join(mainDirectory,folder)
                   for folder in os.listdir(mainDirectory)
                   if folder != 'other']
    return subfolders

