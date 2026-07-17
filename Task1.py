import pandas as pd # Handling data tables
import matplotlib.pyplot as plt # Making charts
import numpy as np # Math operations 

from sklearn.linear_model import LinearRegression #model that learns the coefficients 
from sklearn.preprocessing import OneHotEncoder #converts month numbers (1-12) into binary columns
from sklearn.compose import ColumnTransformer # applies different transformations to different columns
from sklearn.pipeline import Pipeline #chains processing + model into one object
from sklearn.metrics import r2_score, mean_squared_error

"""work on code formatting - splitting into fuctions"""

def main():
    user_input = input("Enter date (YYYY-MM-DD): ") #work on validation / regex 
    if isinstance(user_input, str):
        target_date = pd.to_datetime(user_input)

    Nat_Gas_path = r"C:\Users\alisa\Downloads\Nat_Gas.csv" #will only work on my computer(

    df = pd.read_csv(Nat_Gas_path)

    #print(df.head()) # Look at first 5 rows
    #print(df.dtypes) # Check what data types pandas detected 

    # Converts the data in the Dates column into datetime format 
    df["Dates"] = pd.to_datetime(df["Dates"], format=r"%m/%d/%y")

    # Create a figure and an axis - the figsize is the width and height of figure 
    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(df["Dates"], df["Prices"], marker="o", markersize=4) # Plotting the values on the x and y axes
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.set_title("Natural Gas Prices (at the end of the month)")

    #plt.show()

    # Convert dates to a numeric format for math (since first date)
    df["Days"] = (df["Dates"] - df["Dates"].iloc[0]).dt.days
    #.iloc[0] - gets theh first element
    # without .dt.days it's a pandas Series where every element is a Timestamp object (each elemnt has .year .month .day .dayofweek .is_month_end)
    # with .dt it becomes a Timedelta Series
    #.days is a property of a Timedelta object that returns the number of WHOLE days in taht duration 
    start_date = df["Dates"].iloc[0]
    #print(start_date)

    """ 
    INTERPOLATION METHODS
    - Linear: for smooth gradual changes -- 
    - Cubic Spline: for capturing curvature -- 
    - Seasonal interpolation: for commodities with strong seasonality -> best for Natural gas 
    """
    #SEASONAL INTERPOLATION
    df["Month"] = df["Dates"].dt.month

    #calculation averge seasonal factor by month 
    #monthly_avg = df.groupby("Month")["Prices"].mean()
    #overall_avg = df["Prices"].mean()
    #seasonal_factor = monthly_avg / overall_avg # >1 means above avrage, <1 below 
    #print(f"Seasonal factors by  month:\n{seasonal_factor.round(3)}") #due to the groupby() function

    #EXTRAPOLATION - one hot encoding
    """when comfortable - implement using fourier terms with sklearn or using seasonal factors"""
    # ONE_HOT ENCODING
    """
    | Month   | Jan | Feb | Mar | Apr | ... | Dec |
    | ------- | --- | --- | --- | --- | --- | --- |
    | 1 (Jan) | 1   | 0   | 0   | 0   | ... | 0   |
    | 2 (Feb) | 0   | 1   | 0   | 0   | ... | 0   |
    | 3 (Mar) | 0   | 0   | 1   | 0   | ... | 0   |
    | ...     | ... | ... | ... | ... | ... | ... |
    """
    #print(df["Month"].head())

    #the dummy variable trap - remove the first column for january
    #Price = intercept + trend coefficient(how much price changes per day)*feature(num of days) + February adjustment(how much february differs from the baseline)*dummy variable(1 or 0 depending if month is february) + ...

    #build the preprocessor
    #look at documentation for sklearn.compose.ColumnTransformer

    preprocessor = ColumnTransformer(transformers=[("days", "passthrough", [0]), ("month", OneHotEncoder(drop="first"), [1])]) # "passthrough" needs to be specified, otherwise the columns will be dropped
    #"days" = name of the step (can be anything)
    #"passthrough" = leave Days unchanged 
    # the column number refers to X's columns not the df's 

    #look at documentation for sklearn.pipeline.Pipeline
    #What the Pipeline does: bundles processing and modelling into one object. When fit() is called, it runs the preprocessor first, then fees the data to the regressor

    model = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])

    # preparing X and y
    X = df[["Days","Month"]].values #.values - returns data as a Numpy array, completely stripping away the row indices and column labels
    #need to pass a list of column names - if one set of brakets used, python might interpret as a single column label
    y = df["Prices"].values

    #print(X.shape) #checks dimensions of thevariables 
    #print(y.shape)

    model.fit(X,y) 
    """use model.named_steps to see what the model has learned: .intercept .coef """
    #y_pred = model.predict(X) """can be used for evaluation later on"""
    #print(y_pred)

    price = predict_price(target_date, model, start_date)
    print(f"The price for this date is {price}")

def predict_price(target_date, model, start_date):
    days = (target_date - start_date).days
    month = target_date.month
    X_input = np.array([[days, month]]) #has to be a numpy array 

    return model.predict(X_input)[0] #the [0] is to extract the first elent, as.predict returns an array (even though there is only one element in the array 



"""def extrapolation(target_date, model, start_date):
    days = 
    return 
""" # split predict_price() into interpolation and extrapolation, providing confidence intervals for the extrapolated price  
    

if __name__ == "__main__":
    main()

"""add confidence intervals, look at r2 score, evaluate model  """