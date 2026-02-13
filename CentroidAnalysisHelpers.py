# -*- coding: utf-8 -*-
"""
Created on Fri Mar  7 17:55:37 2025

@author: Emilia
"""
import numpy as np
import pandas as pd

#%%this is for debugging: write into textfile every time a dot is sorted out!
def append_line_to_file(line):
    file_path = 'C:/Users/Emilia/Documents/Data/Healing Camera/testfile.txt'
    # Open the file in append mode ('a')
    with open(file_path, 'a') as file:
        # Write the line to the file
        file.write(line + '\n')

def remove_duplicates(df):
    # Sort the first two columns of each row
    df.iloc[:, :-1] = pd.DataFrame(np.sort(df.iloc[:, :-1].values, axis=1), index=df.index)
    
    # Drop duplicate rows based on the first two columns
    df = df.drop_duplicates(subset=list(df.columns[:-1]))
    df = df.reset_index(drop=True)
    return df

def calculate2PointDistance(centroid_i, centroid_j):
    dx_ij = centroid_i[0]-centroid_j[0]
    dy_ij = centroid_i[1]-centroid_j[1]
    distance = (dx_ij**2+dy_ij**2)**(1/2) 
        
    return distance

def calculate3PointDistance(centroid_i, centroid_j, centroid_h):
    dx_hi = centroid_i[0]-centroid_h[0]
    dy_hi = centroid_i[1]-centroid_h[1]
    dist_hi = (dx_hi**2+dy_hi**2)**(1/2) 
    
    dx_jh = centroid_j[0]-centroid_h[0]
    dy_jh = centroid_j[1]-centroid_h[1]
    dist_jh = (dx_jh**2+dy_jh**2)**(1/2) 
    
    dx_ij = centroid_i[0]-centroid_j[0]
    dy_ij = centroid_i[1]-centroid_j[1]
    dist_ij = (dx_ij**2+dy_ij**2)**(1/2) 
    
    distance = np.mean(np.array([dist_ij, dist_jh, dist_hi]))#calculate mean
    
    return distance

def add_series_of_distances(df, dissapp_centroids_values):
    list_of_distances = []
    for m, indexcomb in df.iterrows():
        if len(indexcomb) == 3:
            distance = calculate2PointDistance(dissapp_centroids_values[indexcomb[0]],
                                               dissapp_centroids_values[indexcomb[1]])
            list_of_distances.append(distance)

        elif len(indexcomb) == 4:
            distance = calculate3PointDistance(dissapp_centroids_values[indexcomb[0]],
                                               dissapp_centroids_values[indexcomb[1]],
                                               dissapp_centroids_values[indexcomb[2]])
            list_of_distances.append(distance)

        else:
            print('warning: neither two-point nor three point test, something is very wrong!')
       
    distances = pd.Series(list_of_distances)
    return distances

def two_point_comparison(dissapp_centroids_values, check_dissapp_centroids, new_centroids_values, check_new_centroids, radius2):
    # %% comnpare two points each to find combined centroids
    list_of_index_combinations = []#prepare list: we will remember the indexes of matching centriods here, the be filtered later. 
    #loop over dissappeared center points #1
    for i, (x_A, y_A, area_A) in enumerate(dissapp_centroids_values):
        #loop over dissappeared center points #2
        for j, (x_B, y_B, area_B) in enumerate(dissapp_centroids_values):
            #calculate expected new location of common centroid
            x_ges = ((x_A*area_A)+(x_B*area_B))/(area_A+area_B)
            y_ges = ((y_A*area_A)+(y_B*area_B))/(area_A+area_B)
    
            #loop over new points
            for k, (x_new, y_new, area_new) in enumerate(new_centroids_values):
                #for each pair of points, calculate the distance between the two points
                dx = x_ges-x_new
                dy = y_ges-y_new
                distance = (dx**2+dy**2)**(1/2)
    
                if distance < radius2:
                    list_of_index_combinations.append([i,j,k])
                    append_line_to_file(f'2 Punkte: {str([np.round(x_A),np.round(y_A)])} {str([np.round(x_B),np.round(y_B)])}, übereinstimmung {str([np.round(x_new),np.round(y_new)])}')
                    
    #convert list of found indices into dataframe: makes filtering easier!
    df_of_index_combinations = pd.DataFrame(list_of_index_combinations) 
    #filter duplicate combinations
    df_of_index_combinations = remove_duplicates(df_of_index_combinations)
    df_of_index_combinations = df_of_index_combinations.reset_index(drop=True)
    
    #add a new column to the dataframe: 
    #what is the distance between the dissappeared centriods for each of these combinations?
    distance_series = add_series_of_distances(df_of_index_combinations, dissapp_centroids_values)
    df_of_index_combinations['distance'] = distance_series
    
    #repeat looping: now, compare the individual hits loop over all trios of fitting centroids once   
    #i is number of row, m is index of row!
    list_of_found_matches = []
    for i, (m, indexcomb1) in enumerate(df_of_index_combinations.iterrows()):   
        #print(f'two-point-test: comparing to index {i} of {len(df_of_index_combinations)}')
        if m not in list_of_found_matches:#check: have we already eliminated this set of dissappeared centroids? if yes, skip this iteration
            #extract indexes of this combo
            idxA1, idxB1, idxNew1, _ = indexcomb1
            
            #collect all trios that contain the Ath centroid.
            list_of_found_matches.append(m)
            #loop  all trios of fitting centroids once:look for matches to the first of the two dissappeared centroids  
            for j, (n, indexcomb2) in enumerate(df_of_index_combinations.iloc[i+1:].iterrows()):            
                if n not in list_of_found_matches:#check: have we already eliminated this set of dissappeared centroids? if yes, skip this iteration
                    idxA2, idxB2, idxNew2, _ = indexcomb2
                    #if there is any match to idxA1, remember this combination (check both positions in the second centroid)
                    if idxA1 == idxA2 or idxA1 == idxB2:
                        #remember index
                        list_of_found_matches.append(n)#index within index combination where match was found    
                    
            #we now have a list of the indexes (within the dataframe) of all index trios
            #that correspond to idxA1 of the mth entry to the trio list.
            
            #we will now compare all these trios, 
            #and select the trio with the lowest distance between the dissappeared centroids, 
            #and then signal to the rest of the algorithm that here, a dissapeared centroid and the matching resulting one have been found. 
            
            #filter dataframe for just matches we found, and compare their distances
            df_only_matches = df_of_index_combinations.loc[list_of_found_matches]
            min_index = df_only_matches['distance'].idxmin()
            
            indexcomb_correct = df_of_index_combinations.loc[min_index]#that is the correct trio of indices!       
            #since I have removed all the 'second' trios from the register,
            #now I just have to set these indices to true in the check lists
            check_dissapp_centroids[int(indexcomb_correct[0])] = True
            check_dissapp_centroids[int(indexcomb_correct[1])] = True
            check_new_centroids[int(indexcomb_correct[2])] = True        
            
            #I can now remove all index combinations from out list of hits that contain idA1, as we have
            #explained this coordinates disappearance. I have already collected these indices in 
            #list_of_found_matches: pop all of these entries from df_of_index_combinations.
            #before that, I might however add some more indeices to that list:
            #If the correct combi was idxA1,idxB1,idxNew1, I can ALSO pop all combinaitons
            #that contain idxB1!
            #(as the dissappeared centroid idxB1 is explained and all other combinations that contain that index dont make sense anymore)
            #If not, I will just keep looping over m, all other combinations with j could still be valid. 
            if min_index == 0:#check: was idxA1,idxB1,idxNew1 the correct combination?
                #loop  all trios of fitting centroids again: now look for matches to j   
                for j, (n, indexcomb2) in enumerate(df_of_index_combinations.iloc[i+1:].iterrows()):#only loop over all higher indexes, as the lower ones will be covered with the outer loop.
                    if n not in list_of_found_matches:#check: have we already eliminated this set of dissappeared centroids? if yes, skip this iteration
                        idxA2, idxB2, idxNew2, _= indexcomb2
                        #if there is any match to idxB1, remember this index
                        if idxB1 == idxA2 or idxB1 == idxB2:
                            # remember this index to skip all future trios from the list of matches: we have taken care of j, so all other combinations with j are invalid
                            list_of_found_matches.append(n)    
                
    return check_dissapp_centroids, check_new_centroids

def three_point_comparison(dissapp_centroids_values, unaccounted_indices, check_dissapp_centroids, new_centroids_values, check_new_centroids, radius2):
    # %% Compare centroids of 3 regions each, and only for unaccounted indices
    list_of_index_combinations = []#prepare list: we will remember the indexes of matching centriods here, the be filtered later. 
    for i, (x_A, y_A, area_A) in enumerate(dissapp_centroids_values[unaccounted_indices,:]):
        #loop over dissappeared center points #2
        for j, (x_B, y_B, area_B) in enumerate(dissapp_centroids_values[unaccounted_indices,:]):
            #loop over dissappeared center points #3
            for h, (x_C, y_C, area_C) in enumerate(dissapp_centroids_values[unaccounted_indices,:]):
                #calculate expected new location of common centroid
                x_ges = ((x_A*area_A)+(x_B*area_B)+(x_C*area_C))/(area_A+area_B+area_C)
                y_ges = ((y_A*area_A)+(y_B*area_B)+(y_C*area_C))/(area_A+area_B+area_C)
        
                #loop over new points
                for k, (x_new, y_new, area_new) in enumerate(new_centroids_values):
                    #for each pair of points, calculate the distance between the two points
                    dx = x_ges-x_new
                    dy = y_ges-y_new
                    distance = (dx**2+dy**2)**(1/2)
        
                    if distance < radius2*2:
                        list_of_index_combinations.append([i,j,h,k])
                        append_line_to_file(f'3 Punkte: {str([np.round(x_A),np.round(y_A)])} {str([np.round(x_B),np.round(y_B)])} {str([np.round(x_C),np.round(y_C)])}, Übereinstimmung {str([np.round(x_new),np.round(y_new)])}')
    
    #convert list of found indices into dataframe: makes filtering easier!
    df_of_index_combinations = pd.DataFrame(list_of_index_combinations) 
    #filter duplicate combinations
    df_of_index_combinations = remove_duplicates(df_of_index_combinations)
    
    #add a new column to the dataframe: 
    #what is the distance between the dissappeared centriods for each of these combinations?
    distance_series = add_series_of_distances(df_of_index_combinations, dissapp_centroids_values)
    df_of_index_combinations['distance'] = distance_series
    
    list_of_found_matches = []#list for indexes that match, to remember later
    #repeat looping: now, compare the individual hits: loop over all quadros of fitting centroids     
    for i, (m, indexcomb1) in enumerate(df_of_index_combinations.iterrows()): 
        #print(f'three-point-test: comparing to index {i} of {len(df_of_index_combinations)}')
        if m not in list_of_found_matches:#check: have we already eliminated this set of dissappeared centroids? if yes, skip this iteration
            #extract indexes of this combo
            idxA1, idxB1, idxC1, idxNew1, _ = indexcomb1
            
            #collect all trios that contain the ith centroid.
            list_of_found_matches.append(m)
            #loop  all trios of fitting centroids once:look for matches to the first of the two dissappeared centroids  
            for j, (n, indexcomb2) in enumerate(df_of_index_combinations.iloc[i+1:].iterrows()):
                if n not in list_of_found_matches:#check: have we already eliminated this set of dissappeared centroids? if yes, skip this iteration
                    idxA2, idxB2, idxC2, idxNew2, _ = indexcomb2
                    #if there is any match to idxA1, remember this combination (check both positions in the second centroid)
                    if idxA1 == idxA2 or idxA1 == idxB2 or idxA1 == idxC2:
                        #remember index
                        list_of_found_matches.append(n) 
                        
            #we now have a list of the indexes (within the dataframe) of all index quads
            #that correspond to idxA1 of the mth entry to the quad list.
            
            #we will now compare all these quads, 
            #and select the quad with the lowest distance between the dissappeared centroids, 
            #and then signal to the rest of the algorithm that here, a dissapeared centroid and the matching resulting one have been found. 
            
            #filter dataframe for just matches we found, and compare their distances
            df_only_matches = df_of_index_combinations.loc[list_of_found_matches]
            min_index = df_only_matches['distance'].idxmin()
            
            indexcomb_correct = df_of_index_combinations.loc[min_index]#that is the correct trio of indices!       
            #since I have removed all the 'second' trios from the register,
            #now I just have to set these indices to true in the check lists
    
            check_dissapp_centroids[int(indexcomb_correct[0])] = True
            check_dissapp_centroids[int(indexcomb_correct[1])] = True
            check_dissapp_centroids[int(indexcomb_correct[2])] = True
            check_new_centroids[int(indexcomb_correct[3])] = True
            #the next iteration will look at a 'fresh' combination of indices.
            
            #I can now remove all index combinations from out list of hits that contain idA1, as we have
            #explained this coordinates disappearance. I have already collected these indices in 
            #list_of_found_matches: pop all of these entries from df_of_index_combinations.
            #before that, I might however add some more indeices to that list:
            #If the correct combi was idxA1,idxB1,idxC1,idxNew1, I can ALSO pop all combinaitons
            #that contain idxB1 and idxC1!
            #(as the dissappeared centroid idxB1 is explained and all other combinations that contain that index dont make sense anymore)
            #If not, I will just keep looping over m, all other combinations with j could still be valid. 
            if min_index == 0:#check: idxA1,idxB1,idxC1,idxNew1 the correct combination?
                #loop  all trios of fitting centroids again: now look for matches to j   
                for j, (n, indexcomb2) in enumerate(df_of_index_combinations.iloc[i+1:].iterrows()):#only loop over all higher indexes, as the lower ones will be covered with the outer loop.
                    if n not in list_of_found_matches:#check: have we already eliminated this set of dissappeared centroids? if yes, skip this iteration
                        idxA2, idxB2, idxNew2, _, _ = indexcomb2
                        #if there is any match to idxB1 or idxC1, remember this index
                        if idxB1 == idxA2 or idxB1 == idxB2 or idxB1 == idxC1 or idxC1 == idxA2 or idxC1 == idxB2 or idxC1 == idxC1:
                            # remember this index to skip this trio in future iterations: we have taken care of j, so all other combinations with j are invalid
                            list_of_found_matches.append(n)  
                                
    return check_dissapp_centroids, check_new_centroids
    