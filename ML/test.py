import requests
import json

test_data = {
    "Month": "Jan",
    "WeekOfMonth": 1,
    "DayOfWeek": "Monday",
    "Make": "Toyota",
    "AccidentArea": "Urban",
    "DayOfWeekClaimed": "Tuesday",
    "MonthClaimed": "Jan",
    "WeekOfMonthClaimed": 2,
    "Sex": "Male",
    "MaritalStatus": "Married",
    "Age": 35,
    "Fault": "Policy Holder",
    "PolicyType": "Sedan - Liability",
    "VehicleCategory": "Sedan",
    "VehiclePrice": "20000 to 29000",
    "Deductible": 400,
    "DriverRating": 2,
    "Days_Policy_Accident": "1 to 7",
    "Days_Policy_Claim": "1 to 7",
    "PastNumberOfClaims": "none",
    "AgeOfVehicle": "2 years",
    "AgeOfPolicyHolder": "31 to 35",
    "PoliceReportFiled": "Yes",
    "WitnessPresent": "No",
    "AgentType": "Internal",
    "NumberOfSuppliments": "none",
    "AddressChange_Claim": "no change",
    "NumberOfCars": "2 vehicles",
    "Year": 1995,
    "BasePolicy": "Liability"
}

try:
    print("Testing API...")
    response = requests.post("http://localhost:8000/predict", json=test_data, timeout=30)
    print(f"Status Code: {response.status_code}")
    if response.status_code == 200:
        print(" Prediction successful!")
        print(json.dumps(response.json(), indent=2))
    else:
        print(f" Error: {response.text}")
except Exception as e:
    print(f" Request failed: {e}")