import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def analyzeNucleationRegions(regions_tables, radius1=1, radius2=1, MaxNumberDissappearedCentroids = 500, dims=(1280, 960)):
    """ 
    Loop over all regions identified in each image. Compare list of region centroids of current and that of next region. In first step, determine whether each dot in new list is already listed in previous list. in second step, determine if new dots are the result of new nucleation or the joining of two combined regions. For that, compare new centriod position to position of calulated new centroid position based on old centroids and region areas. 

    Parameters:
        regions_tables (list of pd.DataFrames): 
            list of dataFrames, columns representing x and y  pos. of the region centroids + areas. One row per region. One dataFrame per image.
        radius1 (float): 
            radius in first step of loop: how close to old point or center does new point have to be to be considered identical
        radius2 (float):
            radius in first step of loop: how close to calculated new point does new point have to be to be considered result of combination of two old regions.
        MaxNumberDissappearedCentroids (int): 
            maximum number of dissappeared centroids to be considered in two point and threepint nalysis: if its more, theres either a time skip or a threshholding problem, and the algorithm will take forever for nothing.
    Returns:
        centers (pd.DataFrame): 
            dataframe containing all identified nucleation centers (x and y coordinates, areas in columns)
        new_centers_array (np.array of float/int): 
            np.array containing the number new true centers appearing in each image
        total_covered_area (np.array of float):
            np.array containing the total covered area in each image
    """        
    import CentroidAnalysisHelpers        
    
    #start with the first image: all of these centroids ARE grain centers. thus, I put them into my list.
    centers = regions_tables[0][['centroid-0','centroid-1','area']]
    #prepare np.array that will contain the amount of new grain centers appearing in every frame.
    new_centers_array = np.zeros(len(regions_tables)-1, dtype=float)
    #total_covered_area array where I will map the total covered area
    total_covered_area = np.zeros(len(regions_tables)-1, dtype=float)
    
    
    # %% iterate over all consecutive images: compare centroid positions and identify true centers
    for idx in np.arange(len(regions_tables)-1):
        print (f"Analysis of centroids: compare image {idx} and {idx-1}")
        #for iteration: which images am I looking at right now?
        current_img = idx
        next_img = current_img+1
    
        #prepare centroid-containing dataframes.
        centroids_old = regions_tables[current_img][['centroid-0','centroid-1','area']]
        centroids_new = regions_tables[next_img][['centroid-0','centroid-1','area']]
        
        #check if there's any centriods in the new dataframe: if not, skip to next index
        if len(regions_tables[next_img]) == 0: 
            #add number of new centers to growthrate analysis
            new_centers_array[idx] = 0
            #calculate total covered area and add that to array.
            total_covered_area[idx] = 0
            
            continue
        
        #For looping:  for this reason, I identify the values in each dataframe
        center_values = centers.values
        old_values = centroids_old.values
        new_values = centroids_new.values
        
        # %% check if centroids are already known and do not need to be added to center list.
        #prepare array with booleans: if I find the same dot in both data frames, the corresponding entry will be changed to true.
        check_old = np.array([False] * len(centroids_old))
        check_new = np.array([False] * len(centroids_new))
    
        #loop over new current set of points
        for j, (x_new, y_new, area_new) in enumerate(new_values):
            #loop over centroids of last image.
            for i, (x_old, y_old, area_old) in enumerate(old_values):
                #for each pair of points, calculate the distance between the two points
                dx = x_old-x_new
                dy = y_old-y_new
                distance = (dx**2+dy**2)**(1/2)
    
                #now check: are these distances smaller than a minimum distance? 
                #If yes: already known point.
                if distance < radius1:
                    check_old[i] = True
                    check_new[j] = True
            #loop over centers that have already been identified in any older image, but for some reason did not appear in previous image
            for i, (x_center, y_center, area_center) in enumerate(center_values):
                #for each pair of points, calculate the distance between the two points
                dx = x_center-x_new
                dy = y_center-y_new
                distance = (dx**2+dy**2)**(1/2)
    
                #now check: are these distances smaller than a minimum distance? 
                #If yes: already known point. ignore it.
                if distance < radius1:
                    check_new[j] = True
                   
        #now use the two masks to fill the lists from above with the dots that dissappeared/are new.
        if len(regions_tables[current_img]) == 0:#if there were no contriods present in previous(first image)
            dissapp_centroids = centroids_old
        else:
            dissapp_centroids  = centroids_old[~check_old]
            
        new_centroids = centroids_new[~check_new]
    
        #access data in dataframes: 
        dissapp_centroids_values = dissapp_centroids.values
        new_centroids_values = new_centroids.values
        
        #prepare boolean arrays:
        check_dissapp_centroids = np.array([False] * len(dissapp_centroids))
        check_dissapp_centroids.dtype = 'bool'
        check_new_centroids = np.array([False] * len(new_centroids))
        check_new_centroids.dtype = 'bool'
        
        if len(dissapp_centroids) < MaxNumberDissappearedCentroids:#if the number of centriods is within reasonable bounds: analyze which dissappeared ones are the result of mergings
        
            print (f"unacounted centroids: {len(dissapp_centroids_values)}")
            print (f"image{idx}, 2-point test")
            # %% comnpare two points each to find combined centroids
            check_dissapp_centroids, check_new_centroids = CentroidAnalysisHelpers.two_point_comparison(dissapp_centroids_values, check_dissapp_centroids, new_centroids_values, check_new_centroids, radius2)
            
            #which indices of the dissappeared centriods are still unexplained?
            unaccounted_indices = np.where(~check_dissapp_centroids)[0]
            
            print (f"unacounted centroids: {len(dissapp_centroids_values[unaccounted_indices,:])}")
            print (f"image{idx}, 3-point test")
            # %% Compare centroids of 3 regions each, 
            check_dissapp_centroids, check_new_centroids = CentroidAnalysisHelpers.three_point_comparison(dissapp_centroids_values, unaccounted_indices, check_dissapp_centroids, new_centroids_values, check_new_centroids, radius2)
    
            # %% Delete Centers that have dissappeared without explanation: artifact in previous image
            #look: which centroids have dissappeared without an explanation (=they are gone, but NOT because they have been replaced pairwise)
            #=> assume that it was an artifact and remove from centers
            fake_centers = dissapp_centroids[~check_dissapp_centroids]
            #merge centers and fake centers to see
            merged_centers = pd.merge(centers, fake_centers, on=['centroid-0', 'centroid-1', 'area'], how='left', indicator=True)
            # Filter the rows which are only in the left dataframe
            merged_centers = merged_centers[merged_centers['_merge'] == 'left_only']
            # Drop the indicator column
            centers = merged_centers.drop(columns='_merge')            
        
        # %% Append list of true centers 
        #what are the new confirmed centers?
        new_centers  = new_centroids[~check_new_centroids]
        #add to centers dataframe!
        centers = pd.concat([centers, new_centers], ignore_index=True)
        #add number of new centers to growthrate analysis
        new_centers_array[idx] = len(new_centers)
    
        #calculate total covered area and add that to array.
        total_covered_area[idx] = np.max(centroids_old.cumsum(axis = 1, )['area'])
    
    #go through centers one last time and delete all that are too similar to each other
    #also delete centers that are directly on the edge of the image: those are not centers that actually lie withing this image, but are next to it.
    check_final = np.array([True] * len(centers))
    for i, (m, all_centers_data_A) in enumerate(centers.iterrows()):
        x_A = all_centers_data_A['centroid-0']
        y_A = all_centers_data_A['centroid-1']
        #check if the center is at the very edge: discard directly
        if x_A<5 or x_A>(dims[1]-5) or y_A<5 or y_A>(dims[2]-5):
            check_final[m] = False
            continue
        #now compare to all the other centers
        for j, (n, all_centers_data_B) in enumerate(centers.iloc[i+1:].iterrows()):
            x_B = all_centers_data_B['centroid-0']
            y_B = all_centers_data_B['centroid-1']
            
            #calculate distance
            dx = x_A-x_B
            dy = y_A-y_B
            distance = (dx**2+dy**2)**(1/2)
            
            if distance < radius1:
                print(distance)
                check_final[m] = False
                break
    #drop all where the distance is too small        
    centers = centers[check_final]
    
    print('evaluation of centers done!')
    print('no, really!')
    return centers, new_centers_array, total_covered_area

def analyzeGrainGrowth(nucleation_array, total_covered_area, specifier='UnknownSample', time_interval=5, pickfrequency = 1):
    """ 
    plot number of new grain centers appearing in each frame, total number of grains, rate of growth for covered area and total covered area over time. 
    With that information I calculate the nucleation time and the recrystallization time:
    1. Nucleation time = time until first nucleation rate starts to increase (Appearance rate of new grains >10% größer als erster Wert)
    2. Recrystallization time = Time until the entire covered AREA is constant.
    
    Parameters:
        new_centers_array (np.array of float/int): np.array containing the number new true centers appearing in each image
        total_covered_area (np.array of float): np.array containing the total covered area in each image
        specifer (str): information about sample to be displayed in figures and in dataFrame
        time_interval (int/float): time between two images [s]
        pickfrequency (int): what fraction of images did I end up using for the analysis?
    Returns:
        nucleation_plot (Matplotlib Figure): Figure containing two panels: nucleation rate and accumulated number of grains over time
        area_plot (Matplotlib Figure): Figure containing two panels: area growth rate and accumulated total area over time
        times (pd.DataFrame): dataframe containing two columns: nucleation time and recrystlalization time. 
    """
    #plot nucleation
    nucleation_plot, axs = plt.subplots(2,1)
    
    #calculate time axis
    times = np.arange(0,len(nucleation_array)*time_interval*pickfrequency,time_interval*pickfrequency)
    #check if times array is larger than other arrays: in that case, the first image wasnt actually at time = 0, crop the array!
    if len(times)>len(nucleation_array):
        lengthdiff = abs(len(times)-len(nucleation_array))
        times = times[lengthdiff:]
    
    #plot number of new grains per frame.
    axs[0].plot(times,
                nucleation_array/(time_interval*pickfrequency), 
                '.', 
                markersize=14)
    
    #frames are taken every 5 seconds
    axs[0].set_xlim([0, len(nucleation_array)*time_interval*pickfrequency])
    axs[0].set_xlabel('time / s')
    axs[0].set_ylim([0,max(nucleation_array)/(time_interval*pickfrequency)+3])
    axs[0].set_ylabel('Appearance rate of new grains / s$^{-1}$')
    
    #plot cumulative grains over time
    cumulative = np.cumsum(nucleation_array, axis=None, dtype=None, out=None)
    axs[1].plot(times,
                cumulative,
                '-r',
                markersize=14)
    
    axs[1].set_xlim([0, len(nucleation_array)*time_interval*pickfrequency])
    axs[1].set_xlabel('time / s')
    axs[1].set_ylim([0,max(cumulative)+3])
    axs[1].set_ylabel('Total number of grains')

    #set title of figure
    nucleation_plot.suptitle(f"Number of Grains, {specifier}", fontsize=16)
    
    #plot covered area
    area_plot, axs = plt.subplots(2,1)

    #plot number of new grains per frame.
    growth = np.diff(total_covered_area,1)
    axs[0].plot(times[1:],
                growth/(time_interval*pickfrequency), 
                '.', 
                markersize=14)
    
    #frames are taken every 5 seconds
    axs[0].set_xlim([0, len(total_covered_area)*time_interval*pickfrequency])
    axs[0].set_xlabel('time / s')
    axs[0].set_ylabel('Rate of increase of covered area / s$^{-1}$')
    
    #plot cumulative area over time
    axs[1].plot(times, 
                total_covered_area,
                '-r', 
                markersize=14)
    
    axs[1].set_xlim([0, len(total_covered_area)*time_interval*pickfrequency])
    axs[1].set_xlabel('time / s')
    axs[1].set_ylim([0,np.nanmax(total_covered_area)+3])
    axs[1].set_ylabel('Total covered area')

    #set title of figure
    area_plot.suptitle(f"Total Covered Area, {specifier}", fontsize=16)
    
    #define nucelation time
    try: 
        idx_start = np.min(np.where(nucleation_array>(nucleation_array[0]*1.1)))
    except Exception as e:
        print(f"Fist image seems to yield maximum nucleation: {e}")
        idx_start = 0
    nucleation_time = idx_start*time_interval*pickfrequency # in s
    
    #define recrystallization time
    try: 
        idx_end = np.nanmin(np.where(np.logical_and(total_covered_area[0:len(total_covered_area)-1] > max(total_covered_area)*0.9,
                                                 np.diff(total_covered_area,1) < 100)))
        crystallization_time = idx_end*time_interval*pickfrequency-nucleation_time
    except: 
        print('nucleation time calculation not possible')
        crystallization_time = 0
        
    #put that into DataFrame
    times = pd.DataFrame([[nucleation_time, crystallization_time]],
                      columns=['Nucleation Time', 'Crystallization Time'],
                      index=[specifier])
    
    return nucleation_plot, area_plot, times 

def analyzeEdges(imgs_grey, specifier='UnknownSample', time_interval=5, no_images=5):
    """
    apply sobel filter after a gaussion blur to each image to be analyzed. then generate an image with colored edges and a histogram with the directions for each selected imaged, return these in lists.

    Parameters:
        imgs_grey (list of np.array): list of image arrays, in greysacle, of all images to be anlyzed
        specifier (str): information about sample to be displayed in figures and in dataFrame
        time_interval (int): time between two images [s]
        no_images (int): number of figures reflecting different points in time to be grnerated and exported
    Returns: 
        figs_sobel (list of Matplotlib Figure): list of figures containing the four resulting images of the sobel filtering at different times
        figs_tintedEdges (list of Matplotlib Figure): list of figures with colored-in edges at different times
        figs_histogram (list of Matplotlib Figure): list of figures with direction histograms at different times
        data_histogram (list of list of float): list of histogram values  for each image (not just those chosen for images
    """
    from skimage import filters
    
    #prepare list for example images
    figs_sobel = []
    #prepare list for example tined images
    figs_tintedEdges = []
    #prepare list for histogram data
    data_histogram = []
    #prepare list for histogram images
    figs_histogram = []

    example_idxs = np.arange(0,len(imgs_grey),int(round(len(imgs_grey)/no_images)))

    for idx in np.arange(0,len(imgs_grey)):
        # Apply Sobel filter
        sobel_x = filters.sobel_h(imgs_grey[idx])  # Horizontal gradient
        sobel_y = filters.sobel_v(imgs_grey[idx])  # Vertical gradient
        
        # Compute gradient magnitude and direction
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        gradient_direction = np.arctan2(sobel_y, sobel_x)
        
        # perform thresholding to detect edges
        threshold = 0.125
        edges = gradient_magnitude > threshold
        
        if idx in example_idxs:
            #plot: 
            fig_sobel, axs = plt.subplots(2,2, figsize = (14,10))
            ax = axs.ravel()
            
            ax[0].imshow(imgs_grey[idx], cmap='gray')
            ax[0].set_title('Original Image')
            
            ax[1].imshow(gradient_magnitude, cmap='viridis')
            ax[1].set_title('Gradient Magnitude')
            
            ax[2].imshow(edges, cmap='binary')
            ax[2].set_title('Edges')
            
            ax[3].imshow(gradient_direction, cmap='hsv')
            ax[3].set_title('Gradient Direction')

            fig_sobel.suptitle(f"Results Sobel Filter, {specifier}, t={idx*time_interval}s", fontsize=16)
            
            plt.tight_layout()
    
            figs_sobel.append(fig_sobel)
        
        ## genergate image with tined edges
        # Create an empty color image
        colored_edges = np.zeros((*edges.shape, 3))
        
        # Normalize gradient direction to [0, 1]. It ranges originally bewteen -pi and pi (-180° to 180°)
        normalized_direction = (gradient_direction + np.pi) / (2 * np.pi)
        
        # Use the normalized direction to color the edges
        colored_edges[edges] = plt.cm.hsv(normalized_direction[edges])[:, :3]
        
        if idx in example_idxs:
            # Display the color-coded edges
            fig_tintedEdges, ax = plt.subplots(1,1,figsize = (20, 10))
            
            ax.imshow(colored_edges)
            ax.set_title(f'Color-coded edges based on gradient direction, {specifier}, t={idx*time_interval}s')
            ax.axis('off')
    
            figs_tintedEdges.append(fig_tintedEdges)
        
        # Convert directions from radians to degrees for the histogram
        edge_directions_degrees = np.degrees(gradient_direction[edges])
        
        # Compute the histogram
        hist, bins = np.histogram(edge_directions_degrees, bins=36, range=(-180, 180))
        data_histogram.append([hist, bins])
        
        # Plot the histogram
        if idx in example_idxs:
            fig_histogram, ax = plt.subplots(1,1,figsize = (10, 5))
            
            ax.bar(bins[:-1], hist, width=np.diff(bins), edgecolor='black')
            ax.set_title(f'Histogram of Gradient Directions on Edges, {specifier}, t={idx*time_interval}s')
            ax.set_xlabel('Gradient Direction (degrees)')
            ax.set_ylabel('Frequency')
            ax.set_ylim([0,4000])
            ax.set_xlim(-180, 180)
        
            figs_histogram.append(fig_histogram)
    
    return figs_sobel, figs_tintedEdges, figs_histogram, data_histogram