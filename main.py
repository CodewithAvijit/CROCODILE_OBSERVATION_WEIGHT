from fastapi import FastAPI,HTTPException
from fastapi.responses import JSONResponse
from typing import Literal
from pydantic import BaseModel,Field,validator,ValidationError,field_validator
import joblib
import sklearn
import pandas as pd

Model=joblib.load("PIPE/FINALPIPE.pkl")
MODEL_VERSION="1.0.0"
MODEL_NAME="RandomForestRegressor"
app=FastAPI(
    title="CROCODILE OBSERVATION WEIGHT PREDICTION MODEL",
    version=MODEL_VERSION,
    description="FROM THIS MODEL WE PREDICT WEIGHT OF CROCODILE USING SOME FEATURES"
)
class Feature(BaseModel):
    Scientific_Name:Literal['Crocodylus moreletii', 'Crocodylus acutus',
       'Crocodylus intermedius', 'Crocodylus palustris',
       'Crocodylus siamensis', 'Osteolaemus osborni', 'Crocodylus suchus',
       'Osteolaemus tetraspis', 'Crocodylus niloticus',
       'Crocodylus raninus', 'Crocodylus porosus', 'Crocodylus rhombifer',
       'Crocodylus mindorensis', 'Crocodylus novaeguineae',
       'Mecistops cataphractus', 'Crocodylus johnstoni',
       'Mecistops leptorhynchus', 'Crocodylus halli']=Field(description="SCIENTIFIC NAME")
    Genus:Literal['Crocodylus', 'Osteolaemus', 'Mecistops']
    Age_Class:Literal['Adult', 'Juvenile', 'Subadult', 'Hatchling']
    Sex:Literal['Male', 'Unknown', 'Female']
    Region:Literal[ 'Belize',
                    'Venezuela',
                    'Mexico',
                    'India',
                    'Thailand',
                    'Central African Republic',
                    'Sudan',
                    'Liberia',
                    'Cambodia',
                    "Côte d'Ivoire",
                    'Indonesia (Borneo)',
                    'Philippines',
                    'Malaysia (Borneo)',
                    'Tanzania',
                    'Congo (DRC)',
                    'Cuba',
                    'Kenya',
                    'Pakistan',
                    'USA (Florida)',
                    'Papua New Guinea',
                    'Australia',
                    'Senegal',
                    'South Africa',
                    'Guatemala',
                    'Colombia',
                    'Sierra Leone',
                    'Indonesia (Papua)',
                    'Guinea',
                    'Nigeria',
                    'Indonesia',
                    'Vietnam',
                    'Cameroon',
                    'Congo Basin Countries',
                    'Egypt',
                    'Mali',
                    'Gabon',
                    'Malaysia',
                    'Niger',
                    'Costa Rica',
                    'Chad',
                    'Iran (historic)',
                    'Laos',
                    'Ghana',
                    'Mauritania',
                    'Uganda',
                    'Sri Lanka',
                    'Nepal']
    Habitat:Literal['Swamps',
                    'Mangroves',
                    'Flooded Savannas',
                    'Rivers',
                    'Reservoirs',
                    'Slow Rivers',
                    'Forest Swamps',
                    'Lakes',
                    'Lagoons',
                    'Small Streams',
                    'Estuarine Systems',
                    'Estuaries',
                    'Marshes',
                    'Freshwater Marshes',
                    'Freshwater Rivers',
                    'Oases',
                    'Large Rivers',
                    'Shaded Forest Rivers',
                    'Coastal Wetlands',
                    'Slow Streams',
                    'Brackish Rivers',
                    'Forest Rivers',
                    'Coastal Lagoons',
                    'Billabongs',
                    'Gorges',
                    'Freshwater Wetlands',
                    'Tidal Rivers',
                    'Oxbow Lakes',
                    'Ponds']
    Conservation_Status:Literal['Least Concern',
                    'Vulnerable',
                    'Critically Endangered',
                    'Data Deficient',
                    'Endangered']
    length:float=Field(ge=0,le=7,example=5.5)
    day:int=Field(gt=0,lt=32,example=4)
    month:int=Field(gt=0,lt=12,example=2)
    year:int=Field(gt=2005,lt=2025,example=2023)
    @validator('day')
    def check_date_validity(cls, v, values):
        month = values.get('month')
        if month:
            days_in_month = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
                            7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
            max_day = days_in_month.get(month, 31)
            if v > max_day:
                raise ValueError(f"Invalid day {v} for month {month}, max allowed is {max_day}")
        return v
    
class output(BaseModel):
    weight:float
@app.get("/")
def about():
    try:
        return JSONResponse(status_code=200,content="CROCODILE WEIGHT PREDICTION MODEL IS RUNNING")
    except Exception as e:
        raise HTTPException(status_code=400,detail=str(e))
        return 
@app.get("/health")
def health_Check():
    return JSONResponse(status_code=200,content={"STATUS":"RUNNING","MODEL":True if Model else False,"MODEL_NAME":MODEL_NAME,"MODEL_VERSION":MODEL_VERSION})

@app.post("/predict",tags=['prediction'],response_model=output)
def predict(data:Feature):
    try:
        value = pd.DataFrame([{
        "Scientific Name": data.Scientific_Name,
        "Genus": data.Genus,
        "Observed Length (m)": data.length,
        "Age Class": data.Age_Class,
        "Sex": data.Sex,
        "Country/Region": data.Region,
        "Habitat Type": data.Habitat,
        "Conservation Status": data.Conservation_Status,
        "Day": data.day,
        "Month": data.month,
        "Year": data.year
        }])
        weight=Model.predict(value)[0]
        weight=round(weight,2)
        return JSONResponse(status_code=200,content={"OBSERVATION WEIGHT":weight})
    except Exception as e:
        return JSONResponse(status_code=500,content=str(e))
