"""
Created on Tue Jun 04 13:49:18 2024

@author: Emilia

Sum up analysis of images I tested out in jupyster notebooks in this folder. Functions include:
1. Load samples
2. Increase contrast of images with sigmodial local filter
3. Threshhold to create binary image
4. Close, then open to improve image quality
5. Identify morphological regions
6. From those morphological regions, calculate real grain centers, nucleation rate and progression of covered area

"""
# %% setup of python and packages
import sys
import os 

#def ImageAnalysis(folder_path, save_to, SampleName, ext):

#import packages and modules
import matplotlib.pyplot as plt
# Turn off interactive mode
plt.ioff()
plt.close('all')
from pathlib import Path
import pandas as pd
import numpy as np

#import externally saved functions
import ImageAnalysisHelpers
import ImageAnalysisFunctions
import MovieHelpers
  
# %% anaylsis script as a function
def runthisshit(folder_path, save_to):
    ext = 'bmp'#extension of images
    
    #whats the sample name and which part of the sample are we looking atß
    pathParts = list(folder_path.parts)
    pathParts = pathParts[-2:]
    SampleName = pathParts[0]
    SamplePart = pathParts[1]
    
    #how high was the frame rate wile recording? (time between images) 
    time_interval=0.1
    #how many images do I want to skip in my analysis 
    #(recommend negative number for time_interval >=1, 
    #for higher framerates reduce number of images by using integer >1. 
    #It'll use 1/pickfrequency of all images, then.)
    pickfrequency = 5
    
    #what is the scale of the images?
    scale_value = 0.4213#px/um
    
    desired_width_inches = 15 #width for output figures
    
    # %% find and import lists of images
    #find all desired image files in this folder
    imgs_with_extension = list(folder_path.glob(f"*.{ext}"))
    """
    # %% Edge detection and directions of Edges
    #loop over all images to run edge detection algorithm
    dataHist = []#prepare list for histogram data to be saved into
    #loop over all images, detet edges and generate data
    for j, image_path in enumerate(imgs_with_extension):
        #read image
        imgs, imgs_grey, aspect_ratio, _ = ImageAnalysisHelpers.readImagesInList([image_path])
        #apply sobel filtering and egde detection
        sobel_images, edges_images, histogram_images, data_histogram = ImageAnalysisFunctions.analyzeEdges(imgs_grey, specifier=SampleName, time_interval=time_interval, no_images=1)
        #check if directory exists, if not create it
        if not os.path.exists(f"{save_to}/histogram_data/"):
            os.mkdir(f"{save_to}/histogram_data/")
        #save these images 
        ImageAnalysisHelpers.saveFiguresInList(sobel_images, [f"{save_to}/histogram_data/sobelFilter_{SampleName}_t{int(j*time_interval)}s"])
        ImageAnalysisHelpers.saveFiguresInList(edges_images, [f"{save_to}/histogram_data/edges_{SampleName}_t{int(j*time_interval)}s"])
        ImageAnalysisHelpers.saveFiguresInList(histogram_images, [f"{save_to}/histogram_data/histogram_{SampleName}_t{int(j*time_interval)}s"])
        #append list of data by the histogram data of the current image
        plt.close('all')
        bins = data_histogram[0][1]
        dataHist.append(data_histogram[0][0])
        
        del imgs, imgs_grey, edges_images, histogram_images, data_histogram
    #get histogram data into dataframe and save and 
    hist_df = pd.DataFrame({'bins': bins[0:-1]})
    for idx, hist in enumerate(dataHist):
        hist_df[f'data{idx*time_interval}s'] = hist
    #save into directory
    hist_df.to_csv(f"{save_to}/histogram_data/histogram_data_{SampleName}", sep=' ')
    """
    
    # %% prepare for loop ing: what are the parameters we want to use in the certain sections?
    #where are the parameters saved?
    params_location = folder_path / 'analysis_settings.txt'
    looping_params, radius_sameCentroid, radius_dissCentroid = ImageAnalysisHelpers.getLoopingParameters(params_location, imgs_with_extension)
    print (looping_params)
    print(radius_sameCentroid, radius_dissCentroid)
    # %%% identify regions and nuclei: loop oer all paths to analyze all images
    regions_tables = []#prepare list for dataframes with regions
    total_covered_area = []#prepare list for total covered area in each frame
    threshold_last = 0.5*255
    counter = 0
    for j, (image_path, thresh_algorithm, neighborhood_localThresholding, thresholdMin, thresholdMax, thresholdValue, o_struct, o_rep, c_struct, c_rep) in enumerate(looping_params):
        if j == 0 or counter > pickfrequency-1:#only use every nth image, starting at the first
            counter = 0
            #read image
            imgs, imgs_grey, aspect_ratio, _ = ImageAnalysisHelpers.readImagesInList([image_path], grayscale='r')
            
            # generate binaries
            print(thresholdMax)
            #increase contrast with sigmodial (this might lead to problems, only use for first few images where there's really nothing to see.)
            if imgs_grey[0].min()>0.05 or imgs_grey[0].max()<0.95:# or (imgs_grey[0].max()-imgs_grey[0].min())<80:
                #only if the darkest pixel is very light, i.e. if there are no grains to see, use sigmodial
                imgs_mod = ImageAnalysisHelpers.sigmodialContrast(imgs_grey, 
                                                                  maxval=1,
                                                                  A=0.35,
                                                                  B=0.1)
            else: 
                imgs_mod = imgs_grey
                
            #threshhold to create binary images
            print(f"thresholding t = {str(round(j*time_interval,1)).zfill(5).replace('.', '_')}")
            imgs_bin, threshold_last = ImageAnalysisHelpers.threshholdForBinary(imgs_mod, 
                                                                algorithm = thresh_algorithm,
                                                                thresholdValue=thresholdValue,
                                                                threshold_last=threshold_last,
                                                                neighborhood_size=neighborhood_localThresholding,
                                                                thresholdMax=thresholdMax, 
                                                                thresholdMin=thresholdMin
                                                                )
            
            # open and close to get rid of artifacts
            #close and open to improve image quality
            imgs_closed = ImageAnalysisHelpers.closeImageList(imgs_bin, 
                                                             reps=c_rep, 
                                                             structElement = c_struct)
            imgs_opened_closed = ImageAnalysisHelpers.openImageList(imgs_closed, 
                                                                    reps=o_rep, 
                                                                    structElement = o_struct)
            
            #imgs_opened_closed = imgs_closed
    
            #identify morphological regions:
            #for nucelation, look at closed and opened images
            imgs_labeled, regions_table = ImageAnalysisHelpers.identifyRegions(imgs_opened_closed)
            #for areas, look at binary images without processing
            _, raw_regions_table = ImageAnalysisHelpers.identifyRegions(imgs_bin)
            
            #append data to the list of dataframes
            regions_tables.append(regions_table[0])#append this to the list of dataframes
            
            #calculate total covered area in this frame
            total_covered_area.append(np.max(raw_regions_table[0].cumsum(axis = 1, )['area']))
            
            # plot and save binary images that have thus been modified
            #create path
            if not os.path.exists(f"{save_to}/binary_image_data/"):
                os.mkdir(f"{save_to}/binary_image_data/")
                
            fig_bin, ax = plt.subplots(1,1, figsize=(desired_width_inches,(desired_width_inches/aspect_ratio)*1))
            ax.imshow(imgs_bin[0], cmap = 'viridis')
            ax.axis('off')
            fig_bin.savefig(f"{save_to}/binary_image_data/{SampleName}_binary_t{str(round(j*time_interval,1)).zfill(5).replace('.', '_')}s", bbox_inches='tight')
            
            #fig_closed, ax = plt.subplots(1,1, figsize=(desired_width_inches,(desired_width_inches/aspect_ratio)))
            #ax.imshow(imgs_opened[0], cmap = 'viridis')
            #ax.axis('off')
            #fig_closed.savefig(f"{save_to}/binary_image_data/{SampleName}_opened_t{str(round(j*time_interval,1)).zfill(5).replace('.', '_')}s", bbox_inches='tight')
            
            fig_closed_opened, ax = plt.subplots(1,1, figsize=(desired_width_inches,(desired_width_inches/aspect_ratio)))
            ax.imshow(imgs_opened_closed[0], cmap = 'viridis')
            ax.axis('off')
            #fig_closed_opened.savefig(f"{save_to}/binary_image_data/{SampleName}_opened_closed_t{str(round(j*time_interval,1)).zfill(5).replace('.', '_')}s", bbox_inches='tight')
        
            fig_labeled, ax = plt.subplots(1,1, figsize=(desired_width_inches,(desired_width_inches/aspect_ratio)))
            ax.imshow(imgs_labeled[0], cmap = 'tab20b')
            ax.plot(regions_table[0]['centroid-1'],regions_table[0]['centroid-0'], '.r')
            ax.axis('off')
            fig_labeled.savefig(f"{save_to}/binary_image_data/{SampleName}_labeled_t{str(round(j*time_interval,1)).zfill(5).replace('.', '_')}s", bbox_inches='tight')
        
            plt.close('all')    
            
            #extract dimension
            dims = np.shape(imgs)
            dimx = dims[1]
            dimy = dims[2]
            
            del imgs, imgs_grey, imgs_mod, imgs_bin,  imgs_opened_closed, imgs_labeled, #imgs_opened
        counter = counter+1#increment counter
        
    #convert covered regions into numpy array for future use
    total_covered_area = np.array(total_covered_area[1:])
    
    # %% anaylze regions by comparing subsequent images: identify true grain centers
    #analyze these regions to see which centroids are actual grain centers.
    centers, nucleation_array, _ = ImageAnalysisFunctions.analyzeNucleationRegions(regions_tables,
                                                                                   radius1=radius_sameCentroid, 
                                                                                   radius2=radius_dissCentroid, 
                                                                                   MaxNumberDissappearedCentroids = 25,
                                                                                   dims=dims)
    #write number of nuclei per frame and covered area per frame into dataframe and save
    times = np.arange(0, len(total_covered_area) * time_interval * pickfrequency, time_interval)
    if len(times) > len(nucleation_array):
        lengthdiff = abs(len(times) - len(nucleation_array))
        times = times[lengthdiff:]
    nucleiData = pd.DataFrame({'time [e2 s]': times, 'new_nuclei':nucleation_array, 'covered_area':total_covered_area})
    nucleiData = nucleiData.fillna(0)
    nucleiData.to_csv(f"{save_to}/nucleiData_{SampleName}.txt", index=False)
    
    #write total number of nuclei and image dimensions into textfile.
    pathParts = list(image_path.parts)
    pathParts = pathParts[-2:]
    ImageAnalysisHelpers.update_text_file(os.path.join(main_dir,"GrainNos.txt"),
                                                       SampleName+'_'+pathParts[0],
                                                       [str(int(np.sum(nucleation_array)))])
    ImageAnalysisHelpers.update_text_file(os.path.join(main_dir,"Dims.txt"),
                                                       SampleName+'_'+pathParts[0],
                                                       [str(dimx),str(dimy)])

    #  generate and save images with centers, scalebars and timestamps
    counter = 0
    for j, image_path in enumerate(imgs_with_extension):
        if j == 0 or counter > pickfrequency-1:#only use every nth image, but always start at the first. 
            counter = 0
            #create path
            if not os.path.exists(f"{save_to}/processed_image_data/"):
                os.mkdir(f"{save_to}/processed_image_data/")
            #load image
            imgs, imgs_grey, _, _ = ImageAnalysisHelpers.readImagesInList([image_path])
            #generate image with the true identified grain centers inscribed.
            imgs_centers = ImageAnalysisHelpers.add_points_to_images(imgs, 
                                                                     centers.loc[:,['centroid-0','centroid-1']], 
                                                                     point_color=(255, 0, 0), 
                                                                     point_radius=2)
    
            #add scale bars and timestamps to all images
            imgs_centers = ImageAnalysisHelpers.add_timestamps_to_images(imgs_centers,
                                                                         interval_seconds=time_interval, 
                                                                         scale_fontsize=25, 
                                                                         starting_time=j*time_interval)
            imgs_centers = ImageAnalysisHelpers.add_scale_bar_to_images(imgs_centers,
                                                                        scale_length=500*scale_value,
                                                                        actual_length=500, 
                                                                        scale_unit='um', 
                                                                        scale_fontsize=25)
        
            imgs = ImageAnalysisHelpers.add_timestamps_to_images(imgs, 
                                                                 interval_seconds=time_interval, 
                                                                 scale_fontsize=25, 
                                                                 starting_time=j*time_interval)
            imgs = ImageAnalysisHelpers.add_scale_bar_to_images(imgs,
                                                                scale_length=500*scale_value,
                                                                actual_length=500,
                                                                scale_unit='um', 
                                                                scale_fontsize=25)
        
            ImageAnalysisHelpers.saveImagesInList(imgs_centers, [f"{save_to}/processed_image_data/{SampleName}_wcenters_t{str(round(j*time_interval,1)).zfill(5).replace('.', '_')}s.{ext}"], method = 'skimage')
            #ImageAnalysisHelpers.saveImagesInList(imgs, [f"{save_to}/processed_image_data/{SampleName}_wscalebars_t{str(round(j*time_interval,1)).zfill(5).replace('.', '_')}s.{ext}"], method = 'skimage')
        counter = counter+1#increment counter
            
    #%% Quantify and plot grain growth: Number of new grains per frame, Total Area covered, Nucleation and crystallization times
    nucleation_plot, area_plot, nucleationTimes = ImageAnalysisFunctions.analyzeGrainGrowth(nucleation_array, 
                                                                                            total_covered_area,
                                                                                            specifier=SampleName,
                                                                                            time_interval=time_interval,
                                                                                            pickfrequency=pickfrequency)
    #save this data and these images
    ImageAnalysisHelpers.saveFiguresInList([nucleation_plot], [f"{save_to}/nucleation_{SampleName}"])
    ImageAnalysisHelpers.saveFiguresInList([area_plot], [f"{save_to}/area_{SampleName}"])
    nucleationTimes.to_csv(f"{save_to}/times_{SampleName}.txt", sep=' ')
    plt.close('all')
    
    # %% generate videos of different progressions and save them
    #now create videos
    #get paths to images with dots/scalebars
    folder_images = Path(f"{save_to}/processed_image_data/")
    center_images_files = list(folder_images.glob(f"*{SampleName}*_wcenters*.{ext}"))
    scalebar_images_files = list(folder_images.glob(f"*{SampleName}*_wscalebars*.{ext}"))
    # create videos
    # MovieHelpers.ImagePathListToMovie(center_images_files,f"{save_to}/movie_centers")
    # MovieHelpers.ImagePathListToMovie(scalebar_images_files,f"{save_to}/movie_raw")
    
    print(f"{len(centers)}")
# %% parameters and settings    
main_dir = Path(r'C:\Users\Emilia\Documents\Data\Healing Camera\25_12_04_ImageAnalysis3')

sub_dirs = [item for item in main_dir.iterdir() if item.is_dir()] 

for sub_dir in sub_dirs[2:3]:
    folder_paths = [item for item in sub_dir.iterdir() if item.is_dir()]#all folders in maindir: all folders to use!
                                                                                                        
        # %% run function
    runthisshit(folder_paths[0], folder_paths[0])
        # for folder_path in folder_paths:
        #     runthisshit(folder_path, folder_path)
     

# %% Beep sound at the end of the script
os.system('echo -e "\a"')