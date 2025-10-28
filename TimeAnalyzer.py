

import pandas as pd
import numpy as np

class TimeAnalyzer():
    def __init__(self, filepath):
        """Empty set containing the required variables"""
        self.filepath = filepath # Import CSV file 
        self.data = None # Entire CSV as pandas dataframe
        self.dates = None # extracted date column only
        self.values = None # Extracted value of the parameter against the time

    def load_data(self, date_column, value_column):
        self.data = pd.read_csv(self.filepath)
        self.dates = pd.to_datetime(self.data[date_column])
        self.values = self.data[value_column].values
        return self.dates, self.values 
    
    def detect_trend (self):
        mid = len(self.values) // 2 # Double slash returns integer, removes any decimals
        first_half = self.values[:mid]
        second_half = self.values[mid:]
        first_half_mean = np.mean(first_half)
        second_half_mean = np.mean(second_half)
        if second_half_mean > first_half_mean * 1.05: # Buffer of 5 percent to determine what can be called as increasing and what can be called as decreasing
            return 'increasing'
        elif second_half_mean < first_half_mean * 0.95:
            return 'decreasing'
        else:
            return 'stable' 
        
    def moving_average(self, window_size):
        averages = []
        # start the loop from the given index value = window_size and go till len(self.values)
        for i in range(window_size, len(self.values)):
            #what will be the values of the window?
            window = self.values[i-window_size:i] 
            avg = np.mean(window)
            averages.append(avg)
        
        return averages
        
    def exponential_moving_average(self, alpha):
        # The EMA equation requires the previous value so the first indec has to be omitted
        ema = [self.values[0]]
        for i in range(1, len(self.values)):
            ema_value = alpha * self.values[i] + (1-alpha) * ema[-1]
            ema.append(ema_value)
        return ema

    def detect_anamolies(self, threshold):
        """detects the unusual spikes from the normal range"""
        mean_values = np.mean(self.values)
        std_values = np.std(self.values)

        anamolies= [] # Empty list for the anamolies
        for i in range(len(self.values)):
            if abs(self.values[i]-mean_values) >threshold * std_values:
                anamolies.append((i, self.values[i]))

        return anamolies

    def detect_seasonality(self):
        """repeating patterns at fixed intervals"""
        chunk_size = len(self.values) // 4
        if chunk_size < 2:
            return 'Not enough data to detect seasonality'
        chunk_means = []
        for i in range(4):
            start = i * chunk_size
            end = start + chunk_size
            chunk = self.values[start:end]
            chunk_means.append(np.mean(chunk))
        
        variance = np.var(chunk_means)
        overall_variance = np.var(self.values)

        if variance < 0.1 * overall_variance:
            return 'Seasonality detected'
        else:
            return 'No clear seasonality'
        
    def forecast(self, periods, window_size =5 ): 
        forecasted_values = []
        last_values = self.values[-window_size:]

        for _ in range(periods):
            prediction = np.mean(last_values)
            forecasted_values.append(prediction)
            # Take prediction and append it to the last values after removing index 1 value
            last_values = np.append(last_values[1:], prediction)
    
        return forecasted_values



