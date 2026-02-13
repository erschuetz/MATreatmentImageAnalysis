# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 12:59:31 2025

@author: Emilia
"""
import pandas as pd 
import PySimpleGUI as sg
import numpy as np

def graft_timeseries(df_long, df_short, time_col="time"):
    # 1. duration covered by the short DF
    duration_short = df_short[time_col].iloc[-1] - df_short[time_col].iloc[0]

    # 2. the corresponding cutoff time in the long DF
    end_time_long = df_long[time_col].iloc[-1]
    cutoff_time = end_time_long - duration_short

    # 3. find index in the long DF where the short DF should start
    #    pick the last row whose time is still ≤ cutoff_time
    cutoff_idx = df_long[df_long[time_col] <= cutoff_time].index[-1]

    # 4. time shift for short DF so its end matches the long DF’s end
    shift_amount = end_time_long - duration_short

    df_short_shifted = df_short.copy()
    df_short_shifted[time_col] = df_short[time_col] + shift_amount

    # 5. Build new dataframe: long until cutoff, short thereafter
    df_combined = pd.concat([
        df_long.loc[:cutoff_idx],
        df_short_shifted
    ], ignore_index=True)

    return df_combined

def read_or_create_dataframe(file_path):
    try:
        # Try to read the existing file
        df = pd.read_csv(file_path, sep=None, engine='python', index_col=0)
    except FileNotFoundError:
        # If the file doesn't exist, create a new DataFrame
        print('Warning: batch data file found in the specified directory; I will create an empty one')
        df = pd.DataFrame(columns=['temperature', 'pressure', 'MA%', 'area', 'pixel resolution'])
    return df

def trytomakefloat(string):
    try:
        result = float(string)
    except:
        result = np.nan
        print('Warning: field contains non-number input. convert to NaN')
    return result

def prompt_for_missing_data(missing_names):
    # Create a layout for the GUI
    layout = [
        [sg.Text('Enter data for missing Samples:')],
        [sg.Text('Sample Name', size=(15, 1)), 
         sg.Text('Temperature [°C]', size=(14, 1)),
         sg.Text('Pressure [mbar]', size=(14, 1)), 
         sg.Text('MA% [%]', size=(14, 1)),
         sg.Text('Area [px^2]', size=(14, 1)), 
         sg.Text('Pixel resolution [px/um]', size=(14, 1)),
         sg.Text(' ', size=(5, 1))], 
        [[sg.Text(name, size=(15, 1)),
          sg.Input(size=(16, 1), key=(name, 'temperature')),
          sg.Input(size=(16, 1), key=(name, 'pressure')),
          sg.Input(size=(16, 1), key=(name, 'MA%')),
          sg.Input(size=(16, 1), key=(name,'area')), 
          sg.Input(size=(16, 1), key=(name,'pixel resolution')), 
          sg.Checkbox('Disable', size=(10, 1), key=(name, 'disable'))]
         for name in missing_names],
        [sg.Button('Submit')]
    ]
    input_list = []

    # Create the window
    window = sg.Window('Enter Missing Data', layout)

    # Event loop
    while True:
        event, values = window.read()
        if event == sg.WINDOW_CLOSED or event == 'Submit':
            break

    window.close()

    # Collect the input data as a list of lists
    for name in missing_names:
        temperature = trytomakefloat(values[(name,'temperature')])
        pressure = trytomakefloat(values[(name,'pressure')])
        MA = trytomakefloat(values[(name,'MA%')])
        area = trytomakefloat(values[(name,'area')])
        pixel_resolution = trytomakefloat(values[(name,'pixel resolution')])
        
        input_list.append([temperature,pressure,MA,area,pixel_resolution])
    
    # Define column names
    columns = ['temperature', 'pressure', 'MA%', 'area', 'pixel resolution']
    
    # Create the DataFrame
    input_data = pd.DataFrame(input_list, index=missing_names, columns=columns)
    input_data = input_data.dropna(axis=0)

    return input_data

from scipy.signal import savgol_filter, wiener
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import UnivariateSpline

def smooth_data(data, method='moving_average', **kwargs):
    """
    Smooth data using the specified method.

    Parameters:
    - data: The input data to be smoothed.
    - method: The smoothing method to use. Options are:
        'moving_average', 'savgol', 'exponential', 'spline', 'gaussian'
    - kwargs: Additional parameters for the smoothing methods.

    Returns:
    - Smoothed data.
    """
    if method == 'moving_average':
        window_size = kwargs.get('window_size', 10)
        return pd.Series(data).rolling(window=window_size, center=True).mean().values

    elif method == 'savgol':
        window_length = kwargs.get('window_length', 10)
        polyorder = kwargs.get('polyorder', 4)
        return savgol_filter(data, window_length, polyorder)

    elif method == 'exponential':
        alpha = kwargs.get('alpha', 0.3)
        smoothed = [data[0]]
        for i in range(1, len(data)):
            smoothed_val = alpha * data[i] + (1 - alpha) * smoothed[i-1]
            smoothed.append(smoothed_val)
        return np.array(smoothed)

    elif method == 'spline':
        s = kwargs.get('s', len(data))
        spline = UnivariateSpline(np.arange(len(data)), data, s=s)
        return spline(np.arange(len(data)))

    elif method == 'gaussian':
        sigma = kwargs.get('sigma', 3)
        return gaussian_filter1d(data, sigma)

    else:
        raise ValueError("Unknown smoothing method.")

def cumsum_changepoint(data, threshold_frac = 100, idx_base = 25):
    """
    Detect first changepoint in a timeseries away from stationary behavior.

    Parameters:
    - data (Series): Time series of datapoints where we want to find the first chngeppoint.
    - threshold_frac (int): determines how large the selectred threshold woll be. The threshold is calculated dividing the maximum of the series by this number.
    - idx_base (int): index up to which we're gonna calculate the background'
    Returns:
    - changepoint_idx: index of detected changepoint
    """
    
    #integrate series for CUMSUM changepoint detection
    integral = data.cumsum()
    
    #determine background: what is the value we're deviating form?
    background = np.mean(integral[0:idx_base])
    #deermine threshold for cumsum: divide the maximum of integral_total_no_of_grains by 1000
    threshold = max(integral-background)/threshold_frac+background
    
    changepoint_idx = min(integral[integral > threshold].index)
    
    return changepoint_idx, threshold, integral

def fit_area(new_points, total_area, time_points, start_parameters=[1.0,1.0]):
    """
    Fit area over time to find out growth rate.
    
    Parameters:
    - new_nuclei (Series): number of new nuclei appearing at each time point
    - covered_area (Series): total covered area over time
    - time (Series): time
    - start_parameters (list of floats): start parameters for fit [r,C]
    
    Returns:
    - area_fitted (Series): fitfunction for covered area
    - growth_rate (float): growthrate in um/timeunit
    - form_factor (flat): fit constant that scales speed of area growth to the shape of growing crystals
    """
    import numpy as np
    from scipy.optimize import minimize

    # Define the model function
    def model(params, new_points, time_points):
        R, C = params
        total_area_pred = np.zeros_like(new_points)
        for i, t_star in enumerate(time_points):
            total_area_pred[i] = C * R**2 * np.sum(new_points[:i+1] * (t_star - time_points[:i+1])**2)
        return total_area_pred

    # Define the objective function for optimization
    def objective(params, total_area_obs, new_points, time_points):
        total_area_pred = model(params, new_points, time_points)
        return np.sum((total_area_obs - total_area_pred)**2)  # Sum of squared differences

    # Initial guess for R and C
    initial_guess = start_parameters

    # Perform the optimization
    result = minimize(objective, initial_guess, args=(total_area, new_points, time_points))

    # Extract the fitted R and C values
    R_fitted, C_fitted = result.x

    print("Fitted R value:", R_fitted)
    
    area_fitted = model(result.x,new_points, time_points)
    
    return area_fitted, R_fitted, C_fitted
