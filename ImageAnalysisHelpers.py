import numpy as np
from PIL import Image, ImageFont, ImageDraw
import pandas as pd
import os
import imageio
from skimage import io
from pathlib import Path

#list of strings creation
def create_custom_list(indices, strings, total_length):
    # Überprüfe, ob die Länge der Indizes-Liste um eins kleiner ist als die der Strings-Liste
    indices = indices[:-1]
    if len(indices) != len(strings) - 1:
        raise ValueError("Die Anzahl der Indizes muss um eins kleiner sein als die Anzahl der Strings.")

    # Erstelle die Liste
    result = []
    for i in range(total_length):
        # Finde den entsprechenden String basierend auf den Indizes
        for j in range(len(indices)):
            if i <= indices[j]:
                result.append(strings.iloc[j])
                break
        else:
            # Wenn kein Index passt, verwende den letzten String
            result.append(strings.iloc[-1])

    return result

def getLoopingParameters(filename, imgs_with_extension):
    #first, get the radii for nuclei analysis later on
    # Read the entire file as a list of lines
    with open(filename, 'r') as file:
        lines = file.readlines()
    
    # Extract radii values
    header_line = lines[1].strip()  # Adjust index if needed
    header_values = header_line.split(',')
    radius_sameCentroid, radius_dissCentroid = int(header_values[0]),int(header_values[1])
    
    #now get the actual looping parameters
    noImages = len(imgs_with_extension)
    df = pd.read_csv(filename,skiprows=3)

    #switchover indices: Where do we switch from one algorithm to the next?
    j_switch = [int(round(fraction*noImages)) for fraction in df['switch fractions']]
    print(f'switches occur: frame Nos {str(j_switch)}')

    #algorithms to use for specific images
    algorithm_list = create_custom_list(j_switch, df['threshold algorithm'], noImages)
    thresholdMaxs = create_custom_list(j_switch, df['max threshold'], noImages)
    thresholdMins = create_custom_list(j_switch, df['min threshold'], noImages)
    thresholdValues = create_custom_list(j_switch, df['auto threshold'], noImages)
    neighborhoods_localThresholding = create_custom_list(j_switch, df['threshold_neighborhood'], noImages)

    opening_structuring_elements_list = create_custom_list(j_switch, df['opening struct element'], noImages)
    opening_reps_list = create_custom_list(j_switch, df['opening repetitions'], noImages)

    closing_structuring_elements_list = create_custom_list(j_switch, df['closing struct element'], noImages)
    closing_reps_list = create_custom_list(j_switch, df['closing repetitions'], noImages)
        
    #collect parameters to loop
    looping_params = zip(imgs_with_extension, 
                        algorithm_list,
                        neighborhoods_localThresholding,
                        thresholdMins, thresholdMaxs,
                        thresholdValues,
                        opening_structuring_elements_list, opening_reps_list,
                        closing_structuring_elements_list, closing_reps_list)
    
    return looping_params, radius_sameCentroid, radius_dissCentroid

def update_text_file(filename, search_key, new_values):
    """
    Modify a text file by updating the row where the first column matches search_key.
    
    :param filename: The text file to modify
    :param search_key: The string to search for in the first column
    :param new_values: A list of new values to replace the row
    """
    # Ensure file exists before reading
    if not os.path.exists(filename):
        with open(filename, "w") as file:
            pass  # Creates an empty file if it does not exist
    
    lines = []
    
    # Read the file
    with open(filename, "r") as file:
        lines = file.readlines()

    found = False
    
    # Modify the matching row if found
    for i, line in enumerate(lines):
        parts = line.strip().split()  # Assuming space-separated columns
        if parts and parts[0] == search_key:
            lines[i] = f"{search_key} {' '.join(new_values)}\n"
            found = True
            break  # Stop after finding the first match
            
    # If the file is empty or no matching row was found, append a new row
    if not found:
        lines.append(f"{search_key} {' '.join(new_values)}\n")
    
    # Write the modified content back
    with open(filename, "w") as file:
        file.writelines(lines)

def saveFiguresInList(listOfFigures, listOfImagePaths):
    """
    Save a list of Matplotlib figures to specified output paths.

    Parameters:
        listOfFigures (list of matplotlib figures): List of figures to be saved.
        listOfImagePaths (list of str): List of output paths for saving each image.
    """
    
    # Make sure the number of image arrays matches the number of output paths
    if len(listOfFigures) != len(listOfImagePaths):
        raise ValueError("Number of figures must match the number of output paths.")

    # Iterate over the list of figures and output paths simultaneously
    for figure, output_path in zip(listOfFigures, listOfImagePaths):
        # Create the directory if it doesn't exist
        
        figure.savefig(output_path, bbox_inches='tight')

def saveImagesInList(listOfImages, listOfImagePaths, method = 'skimage'):
    """ 
    finds all image files in a list of image paths and writes the read image arrays
    into a List.

    Parameters:
        listOfImages (list of np.array): Images to be saved
        listOfImagePaths (list of str or path objects): list of paths containing all the images.
        method (string): either 'skimage' or othe package: specify which package to save the image with
    """
    from skimage import io
    
    # Make sure the number of image arrays matches the number of output paths
    if len(listOfImages) != len(listOfImagePaths):
        raise ValueError("Number of image arrays must match the number of output paths.")
    
    # Iterate over the list of image arrays and output paths simultaneously
    for img, output_path in zip(listOfImages, listOfImagePaths):
        # make sure the values are in the correct range
        if img.max() <= 1.0:
            img = img * 255.0
        elif img.max()>255.0:
            img = (img / img.max()) * 255
        
        # Convert to an 8-bit unsigned integer type
        img = img.astype(np.uint8)
        
        #save image
        io.imsave(output_path, img)

def readImagesInList(listOfImagePaths, method = 'skimage', grayscale = 'gray'):
    """ 
    finds all image files in a list of image paths and writes the read image arrays
    into a List.

    Parameters:
        listOfImagePaths (list of str or path objects): 
            list of paths containing all the images.
        method (string): 
            either 'skimage' or 'czifile' specify which package to load the image with
        grayscale (string): 
            specify how grayscale is generated. 
            Possible values 'gray' (for grayscale), 
            'r', 'g', 'b', for red, green and blue color channel.
    Returns:
        images (list of np.array): 
            List of images.
        images_greyscale_list (list of np.array): 
            list of greyscale images
        aspect_ratio (float): 
            aspect ratio
        metadata (list of dict): 
            list of dicts with metadata to each image, only really available when importing with czifile
    """    
    ## prepare list for images
    images_list = []
    images_greyscale_list = []
    metadata = []
    for idx, pathname in enumerate(listOfImagePaths):
        if method == 'skimage':
            import skimage as ski
            image = ski.io.imread(pathname)
            images_list.append(image)
            images_greyscale_list.append(ski.color.rgb2gray(image))
            metadata.append({})
        elif method == 'czifile':
            import czifile
            with czifile.CziFile(pathname) as czi:
                # Extract the image data and metadata
                image = czi.asarray()
                metadata.append(czi.metadata(raw=False))
            
            image = np.squeeze(image, axis=0)
            
            # Ensure the image data type is 16-bit unsigned integer
            if image.dtype != np.uint16:
                raise ValueError("Expected 16-bit unsigned integer image data")
                
            # Normalize the 16-bit image data to 8-bit for display
            normalized_image = (image / np.max(image) * 255).astype(np.uint8)

            images_list.append(normalized_image)

            # Convert to grayscale using the standard luminosity method
            # The weights (0.2989, 0.5870, 0.1140) are derived from the perceived luminance
            if grayscale == 'gray':
                image_gray = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140])
            elif grayscale == 'r':
                image_gray = np.dot(image[...,:3], [1, 0, 0])
            elif grayscale == 'g':
                image_gray = np.dot(image[...,:3], [0, 1, 0])
            elif grayscale == 'b':
                image_gray = np.dot(image[...,:3], [0, 0, 1])
            else:
                print('error: no known color specifier for grayscale generation: use "gray" as a default')
                image_gray = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140])
                
            # Convert to uint8
            image_gray = image_gray.astype(np.uint8)
            images_greyscale_list.append(image_gray)

    #determine aspect ratio
    height, width = np.shape(images_list[0])[0:2]
    aspect_ratio = width/height

    return images_list, images_greyscale_list, aspect_ratio, metadata

def sigmodialContrast(imgs, maxval=1, A=0.45, B=0.045):
    """ 
    applies sigmodial local transformation to each image in a list of np.array-images to increase contrast.
    only greyscale images (or images with only 1 color channel) can be used.

    Parameters
    ----------
        ListOfImages: list of np.array 
            list of arrays containing all the images.
        maxval: int
            either 1 or 255, maximum color value of the image used
        A: int
            parameter for sigmodial: 
            where is it centered?
        B: int
            parameter for sigmodial: 
            how steep is it?
    Returns
    ----------
        Imgs_contrast: list of np.array 
            List of modified images.
    """
    
    #define sigmodial function
    f = lambda I: maxval/(1+np.exp((A-I)/B)) 
    #these parameters need to be adjusted. if the maximum value is 255 instead of 1, the whole thing needs to be multiplied with 255.

    imgs_contrast = []

    for idx, img in enumerate(imgs):
        imgs_contrast.append(f(img).astype('float16'))#apply sigmodial
        print(f"sigmodial for contrast image {idx}")

    return imgs_contrast

def threshholdForBinary(ListOfImages, algorithm='local', neighborhood_size=251, threshold_last=1, thresholdValue=0.5,thresholdMax=0.8, thresholdMin=0.2):
    """ 
    threshhold list of images to create binaries. Local or global thresholsing. If Local threshholding used, 
    choose either local_treshold function or local otsu algorithm. If local computed threshold is higher than value specifiec by threshhold parameter, the global threshold parameter is used for that pixel (otherwise whicht background will be thresholded.)
    Local otsu takes >10x longer to compute though.

    Parameters
    ----------
        ListOfImages (list of np.array): 
            list of arrays containing all the images.
        algorithm (str): 
            which algorithm is to be used? Options: 'global_manual', 'local',
            'local_otsu', 'global_otsu','global_isodata', 'global_minimum',
            'global_triangle'
        neighborhood_size (int): 
            how large is the neighborhood to be used for local thresholding? 
            default set to 251. for otsu, half this number is used for disk radius.
        thresholdValue (np.int32 between 0 and 255, np.ndarray or np.int32 (depends on local or global)): 
            threshhold used for manual global threshholding, or as a default threshold should the algorithm fail
        threshold_last:
            np.ndarray of np.int32
            Threshold Value from last iteration, to check for differences.
        thresholdMax (np.int32 between 0 and 255): 
            upper boundary above which no local threshold shall be used. 
        thresholdMin(
            np.int32 between 0 and 255): 
            lower boundary below which no local threshold shall be used. 
    Returns
    ----------
    binary_imgs: list of np.array
        List of binary images.
    threshold: np.ndarray or np.int32
        threshold(s) used for thresholding in this funciton, either local or global
        
    """
    import skimage.filters as filters
    from skimage.morphology import disk
    from skimage.util import img_as_ubyte
    
    def replace_values_with_mask(list1, list2, mask):
        # Ensure the dimensions match
        if not (len(list1) == len(list2) == len(mask)):
            raise ValueError("All lists must have the same number of sublists.")
    
        for i in range(len(list1)):
            if not (len(list1[i]) == len(list2[i]) == len(mask[i])):
                raise ValueError("All sublists must have the same length.")
    
            for j in range(len(list1[i])):
                if mask[i][j]:
                    list1[i][j] = list2[i][j]

        return list1

    def checkThresholdLevels(threshold, thresholdValue, threshold_last, thresholdMax, thresholdMin):
        """
        Make sure the thresholds (=binary array or float value after whichever algorithm) 
        we get are within the limits we define in thresholdMax and thresholdMin!, also ThresholdValue
        If not, replace with said value!

        Parameters
        ----------
        threshold : 
            np.ndarray or np.int32
            Threshold value(s) resulting from threshold algorithm chosen
        thresholdValue : 
            np.ndarray of np.int32
            Threshold value from first iteration, to check differences if something REALLY goes wrong
        threshold_last:
            np.ndarray of np.int32
            Threshold Value from last iteration, to check for differences.
        thresholdMax : 
            TYPE
            upper boundary above which no local threshold shall be used
        thresholdMin :
            TYPE
            lower boundary above which no local threshold shall be used
        Returns
        -------
        threshold_corrected: np.ndarray or np.int32
            corected threshold value(s)

        """
        if isinstance(threshold, np.ndarray): #for local thresholding: we have an array
            #compare threshold to minimum and maximum values
            threshold[threshold > thresholdMax] = thresholdMax
            threshold[threshold < thresholdMin] = thresholdMin
            
            #if first round and thresholdvalue still a single float, expand it into ndarray
            if isinstance(thresholdValue, np.int32) or isinstance(thresholdValue, float) or isinstance(thresholdValue, np.int64):
                thresholdValue = np.full(threshold.shape, thresholdValue, dtype=np.int32)
                
            #if first round and threshold_old  still a single float, expand it into ndarray
            if isinstance(threshold_last, np.int32) or isinstance(threshold_last, float) or isinstance(threshold_last, np.int64):
                threshold_last = np.full(threshold.shape, threshold_last, dtype=np.int32)
            
            #compare threshold to thresholdValue. If that difference is too large, use Threshold alue
            threshold_diff = abs(threshold.astype(np.int16)-thresholdValue.astype(np.int16))
            if threshold_diff.max()>150:#if the difference between the thresholds is too large in a single pixel, use the thresholdValue
                mask = threshold_diff > 150    
                replace_values_with_mask(threshold, thresholdValue, mask)
                print('warning: new threshold is locally unexpectedly different from thresholdValue. Use ThresholdValue in those pixels')
            
            #compare threshold to threshold_last. If that difference is too large, use Threshold_last
            threshold_diff2 = abs(threshold.astype(np.int16)-threshold_last)
            if threshold_diff2.max()>100:#if the difference between the thresholds is too large in a single pixel, use the thresholdValue
                mask = threshold_diff2 > 100    
                replace_values_with_mask(threshold, threshold_last, mask)
                print('warning: new threshold is locally unexpectedly different from last threshhold. replace those pixels.')
            
        elif isinstance(threshold, np.int32):#for global thresholding: we only have a number
            #if threshhodValue and threshhold_last arrays: convert!
            if isinstance(thresholdValue, np.ndarray) or isinstance(threshold_last, np.ndarray):
                thresholdValue = np.mean(thresholdValue).astype(np.int32)
                threshold_last = np.mean(threshold_last).astype(np.int32)
            
            #compare threshold to minimum and maximum values
            if threshold > thresholdMax:
                threshold = thresholdMax
            elif threshold < thresholdMin:
                threshold = thresholdMin
                print('warning: new threshold is lower than minimum value. Use minimum value.')
        
            #compare threshold to thresholdValue. If that difference is too large, use Threshold alue
            if abs(threshold-thresholdValue)>200:
                threshold = thresholdValue
                print('warning: new threshold is unexpectedly different from thresholdValue. Use ThresholdValue')
            
            #compare threshold to threshold_last. If that difference is too large, use Threshold_last
            if abs(threshold-threshold_last)>75:
                threshold = threshold_last
                print('warning: new threshold is unexpectedly different from last threshhold. Use that.')
        
        else:
            print('error: unknown datatype of threshold')
            threshold = thresholdValue
        
        return threshold
    
    #convert images before thresholding so algorithms can cope
    ListOfImages = [img_as_ubyte(img) for img in ListOfImages]

    binary_imgs = []
    for img in ListOfImages: 
        try: 
            if algorithm == 'local':
                # calculate image with local threshold
                threshold = filters.threshold_local(img, neighborhood_size,
                                                       method='gaussian', mode='nearest',
                                                       offset=0)
            elif algorithm == 'global_manual':
                threshold = thresholdValue
            elif algorithm == 'local_otsu':
                #claculate image with local otsu threshold (and the same block size)
                footprint = disk(neighborhood_size/2)
                img = img_as_ubyte(img)
                threshold = filters.rank.otsu(img, footprint)#this returns an image containing the local threshhold in each pixel
            elif algorithm == 'global_otsu':
                # Apply minimum thresholding
                threshold = filters.threshold_otsu(img)
            elif algorithm == 'global_isodata':
                # Apply minimum thresholding
                threshold = filters.threshold_isodata(img)
                # Create a binary image based on the threshold
            elif algorithm == 'global_minimum':
                # Apply minimum thresholding
                threshold = filters.threshold_minimum(img)
            elif algorithm == 'global_triangle':
                # Apply minimum thresholding
                threshold = filters.threshold_triangle(img)
            else:
                print('error: no known threshhold algorithm. Using valúe given')
                threshold = thresholdValue 
        except Exception as e:  # If thresholding doesnt work on this image, use generig treshold
            threshold = threshold_last 
            print(f"An error occurred during thresholding: {e}. Using threshold_last")
            
        #check if threshold is within limits and not too different from thresholdMax
        threshold = checkThresholdLevels(threshold, thresholdValue, threshold_last, thresholdMax, thresholdMin)
        #threshold image and append to image list
        binary_img = img <= threshold
        binary_imgs.append(binary_img.astype(np.uint8))
        print(f"thresholding image, threshold {threshold}")
        
    return binary_imgs, threshold

def extract_frames(video_path, output_folder):
    """ 
    extract all the frames from a video file and extract each drame as a bmp.
    
    Parameters
    ----------
        viedeo_path:
            (Path object): location and name of the video file
        reps:
            (Path object): where to save the images
    """
    import cv2
    import os

    # Open the video file
    cap = cv2.VideoCapture(str(video_path))

    # Check if the video opened successfully
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    frame_count = 0
    while True:
        # Read the next frame
        ret, frame = cap.read()
        if not ret:
            break

        # Define the frame filename
        frame_filename = os.path.join(output_folder, f'frame_{frame_count:06d}.bmp')

        # Save the frame as a .bmp file
        cv2.imwrite(frame_filename, frame)

        frame_count += 1

    # Release the video capture object
    cap.release()
    print(f"Extracted {frame_count} frames.")

def closeImageList(binary_imgs, reps = 2, structElement = '3x3cross'):
    """ 
    close a list of images to get rid of artifacts: use a 'cross' shaped structuring element and the 
    specified number of repetitions.

    Parameters:
        binary_imgs (list of np.array): list of arrays containing all the binary images.
        reps (int): number of repetitions for closing
        structElement (str): specify which structuring element to use. Valid options: 2x2square(square of 1es), 1disc(same as 3x3 cross), 2disc. 3disc, 4disc, 5disc, 7disc, 10disc
    Returns:
        list of np.array: List of closed binary images.
    """
    import skimage as ski
    
    #create structuring element
    if structElement == '1disc':
        structuring_element = ski.morphology.disk(1)
    elif structElement == '2disc':
        structuring_element = ski.morphology.disk(2)
    elif structElement == '3disc':
        structuring_element = ski.morphology.disk(3)
    elif structElement == '4disc':
        structuring_element = ski.morphology.disk(4)
    elif structElement == '5disc':
        structuring_element = ski.morphology.disk(5)
    elif structElement == '7disc':
        structuring_element = ski.morphology.disk(7)
    elif structElement == '10disc':
        structuring_element = ski.morphology.disk(10)
    elif structElement == '2x2square':
        structuring_element = np.ones((2,2))
    else:
        print('Error: structutring element not known')

    #create list to save close images
    imgs_closed = []

    #close image
    for idx, img in enumerate(binary_imgs):
        img_closed = ski.morphology.binary_closing(img, footprint = [(structuring_element, reps)])
        imgs_closed.append(img_closed.astype(float))

    return imgs_closed

def openImageList(binary_imgs, reps = 2, structElement = '3x3cross'):
    """ 
    open a list of images to get rid of artifacts: use a 'cross' shaped structuring element and the        specified number of repetitions.

    Parameters:
        binary_imgs (list of np.array): list of arrays containing all the binary images.
        reps (int): number of repetitions for closing
        structElement (str): specify which structuring element to use. Valid options: 2x2square(square of 1es), 1disc(same as 3x3 cross), 2disc. 3disc, 4disc, 5disc, 7disc, 10disc
    Returns:
        list of np.array: List of closed binary images.
    """
    import skimage as ski

    #create structuring element
    if structElement == '1disc':
        structuring_element = ski.morphology.disk(1)
    elif structElement == '2disc':
        structuring_element = ski.morphology.disk(2)
    elif structElement == '3disc':
        structuring_element = ski.morphology.disk(3)
    elif structElement == '4disc':
        structuring_element = ski.morphology.disk(4)
    elif structElement == '5disc':
        structuring_element = ski.morphology.disk(5)
    elif structElement == '7disc':
        structuring_element = ski.morphology.disk(7)
    elif structElement == '10disc':
        structuring_element = ski.morphology.disk(10)
    elif structElement == '2x2square':
        structuring_element = np.ones((2,2))
    else:
        print('Error: structutring element not known')

    #create list to save close images
    imgs_opened = []

    #close image
    for idx, img in enumerate(binary_imgs):
        img_opened = ski.morphology.binary_opening(img, footprint = [(structuring_element, reps)])
        imgs_opened.append(img_opened.astype(float))

    return imgs_opened

def identifyRegions(binary_imgs):
    """ 
    Calculate and label the different regions in a list of binary image arrays

    Parameters:
        binary_imgs (list of np.array): list of arrays containing all the binary images.
    Returns:
        labeled_imgs (list of np.array): List of labeled binary images with regions.
        regions_tables (list of pd.DataFrame): list of dataFrames with columns representing the x and y         position of the region centroids and their areas. One row per region. One dataFrame per image.
    """
    import skimage as ski
    
    imgs_labeled = []
    regions_tables = []
    
    for idx, img in enumerate(binary_imgs):        
        labeled_img = ski.measure.label(img)
        regions_table = ski.measure.regionprops_table(labeled_img, properties=('centroid', 'area'))
        regions_tables.append(pd.DataFrame(regions_table))
        imgs_labeled.append(labeled_img.astype(np.uint8))

    return imgs_labeled, regions_tables

def add_scale_bar_to_images(image_list, scale_length=400, actual_length=1, scale_unit='pixels', scale_color=(255, 255, 255), scale_fontsize=10):
    """
    Add a scale bar to each image in a list of image arrays.

    Parameters:
        image_list (list of np.array or PIL.Image.Image): List of image arrays or PIL images.
        scale_length (float or list of floats): Length of the scale bar in pixels, for each image.
        actual_length (float or list of floats): length of the scalebar in [unit], for each image
        scale_unit (str): Unit of the scale bar ('pixels', 'micrometers', etc.).
        scale_color (tuple): Color of the scale bar in RGB format (default is white).
        scale_fontsize (int): Font size for the scale label.

    Returns:
        list of PIL.Image.Image: List of images with the added scale bars.
    """
    images_with_scale = []

    scale_color = f"rgb{scale_color}"
    
    #check: does length of scale settings match number of images? if not, extend float into list
    if not isinstance(scale_length, list):
        if isinstance(scale_length, float) or isinstance(scale_length, int):
            scale_length = [scale_length for i in np.arange(len(image_list))]
        else:
            print('error: scale_length is not a numeral!')
    elif not len(scale_length) == len(image_list):
        print('error: list of scale_lengths is not equal length of image list')
    #same for actual_lenghts
    if not isinstance(actual_length, list):
        if isinstance(actual_length, float) or isinstance(actual_length, int):
            actual_length = [actual_length for i in np.arange(len(image_list))]
        else:
            print('error: actual_length is not a numeral!')
    elif not len(actual_length) == len(image_list):
        print('error: list of actual_length is not equal length of image list')

    for image, scale_length_here, actual_length_here in zip(image_list, scale_length, actual_length):
        # Convert image array to PIL Image object if it's a NumPy array
        if isinstance(image, np.ndarray):
            # Assuming `image` is the array
            image = np.squeeze(image)  
            image = Image.fromarray(image)

        # Create a copy of the original image
        image_with_scale = image.copy()

        # Calculate scale bar dimensions relative to the image size
        image_width, image_height = image_with_scale.size
        scale_bar_height = int(image_height * 0.01)  # Height of the scale bar (1% of image height)
        scale_bar_width = int(scale_length_here)  # Width of the scale bar

        # Calculate scale bar position (bottom right corner with a margin of 25 pixels)
        scale_bar_x = image_width - scale_bar_width - 25
        scale_bar_y = image_height - scale_bar_height - 25

        # Draw the scale bar
        draw = ImageDraw.Draw(image_with_scale)
        draw.rectangle([scale_bar_x, scale_bar_y, scale_bar_x + scale_bar_width, scale_bar_y + scale_bar_height],
                       fill=scale_color)

        # Add text label for the scale bar
        scale_label = f"{actual_length_here} {scale_unit}"
        font = ImageFont.truetype('arialbd.ttf', scale_fontsize)  # Default font for simplicity; replace if needed
        draw.text((scale_bar_x, scale_bar_y - scale_fontsize - 25), scale_label, font=font, fill=scale_color)

        images_with_scale.append(np.array(image_with_scale))

    return images_with_scale

def add_timestamps_to_images(images, interval_seconds=5, scale_fontsize=25, starting_time=0):
    """
    Adds timestamps to the top right corner of a list of images.

    Parameters:
        images (list of np.array): List of images as numpy arrays.
        interval_seconds (int): The time interval in seconds between two consecutive images.
        scale_fontsize (int): SCale of the fontsize, default is 25
        starting_time (int): starting time in s-- what time should the first (or only) timestamp show?
    Returns:
        list of np.array: List of images with timestamps.
    """
    from PIL import Image, ImageDraw, ImageFont
    import datetime

    start_time = datetime.datetime(1, 1, 1, 0, 0, 0)+datetime.timedelta(seconds=starting_time)
    images_with_timestamps = []

    for i, img_array in enumerate(images):
        img = Image.fromarray(img_array)
        current_time = start_time + datetime.timedelta(seconds=i * interval_seconds)
        timestamp = current_time.strftime("%H:%M:%S")
        draw = ImageDraw.Draw(img)

        # Using a larger font size for visibility
        font = ImageFont.truetype('arialbd.ttf', scale_fontsize)  # Default font for simplicity; replace if needed
        
        # Define the text color (red) and check if the text will be visible
        text_color = "rgb(0, 0, 0)"  # black color
        bg_color = "rgb(255, 255, 255)"  # White background color (if needed for contrast)

        # Calculate text size and position using textbbox
        text_bbox = draw.textbbox((0, 0), timestamp, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        position = (img.width - text_width - 5, 5)  # 10 pixels from the top right corner

        # Debugging: Print text position and dimensions
        #print(f"text_bbox: {text_bbox}, Position: {position}, Size: {text_width}x{text_height}")

        # Optional: Draw a background rectangle for better text visibility
        draw.rectangle([position[0] - 5, position[1] - 5, position[0] + text_width + 15, position[1] + text_height + 15], fill=bg_color)

        # Add the timestamp to the image
        draw.text(position, timestamp, fill=text_color, font=font)

        # Convert the PIL image back to a numpy array
        img_with_timestamp = np.array(img)
        
        # Add the image to the list
        images_with_timestamps.append(np.array(img_with_timestamp))
    
    return images_with_timestamps



def add_points_to_images(image_list, coordinates_df, point_color=(255, 0, 0), point_radius=3):
    """
    Add points to each image in a list of image arrays.

    Parameters:
        image_list (list of np.array): List of image arrays.
        coordinates_df (pd.DataFrame): DataFrame with 'x' and 'y' columns for point coordinates.
        point_color (tuple): Color of the points in RGB format (default is red).
        point_radius (int): Radius of the points.

    Returns:
        list of np.array: List of images with the added points.
    """
    images_with_points = []

    # Convert the point color to a format that Pillow can use
    point_color = f"rgb{point_color}"
    
    for image in image_list:
        # Convert image array to PIL Image object if it's a NumPy array
        if isinstance(image, np.ndarray):
            # Assuming `image` is the array
            image = np.squeeze(image)  
            image = Image.fromarray(image)

        # Create a copy of the original image
        image_with_points = image.copy()

        # Draw the points
        draw = ImageDraw.Draw(image_with_points)
        for _, row in coordinates_df.iterrows():
            x = row['centroid-1']
            y = row['centroid-0']
            draw.ellipse((x - point_radius, y - point_radius, x + point_radius, y + point_radius),
                         fill=point_color, outline=point_color)

        # Convert image back to NumPy array if needed
        images_with_points.append(np.array(image_with_points))

    return images_with_points