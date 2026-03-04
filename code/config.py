# Refactored for Indian Crime Dataset

import os
import numpy as np

PROJECT_DIR = os.path.abspath(os.path.dirname("__file__"))

################################################################### Dataset ###################################################################

CRIME_TYPE = [
    'BURGLARY', 'ASSAULT', 'IDENTITY THEFT', 'HOMICIDE', 
    'KIDNAPPING', 'VANDALISM', 'VEHICLE - STOLEN', 'FRAUD'
]

CRIME_TYPE_NUM = len(CRIME_TYPE)

CITIES_COORDS = {
    'Visakhapatnam': (17.6868, 83.2185), 'Vijayawada': (16.5062, 80.6480),
    'Itanagar': (27.0844, 93.6053), 'Tawang': (27.5864, 91.8661),
    'Guwahati': (26.1158, 91.7086), 'Dibrugarh': (27.4728, 94.9120),
    'Patna': (25.5941, 85.1376), 'Gaya': (24.7914, 85.0002),
    'Raipur': (21.2514, 81.6296), 'Bilaspur': (22.0797, 82.1409),
    'Panaji': (15.4909, 73.8278), 'Margao': (15.2750, 73.9667),
    'Ahmedabad': (23.0225, 72.5714), 'Surat': (21.1702, 72.8311),
    'Faridabad': (28.4089, 77.3178), 'Gurugram': (28.4595, 77.0266),
    'Shimla': (31.1048, 77.1734), 'Dharamshala': (32.2190, 76.3234),
    'Ranchi': (23.3441, 85.3096), 'Jamshedpur': (22.8046, 86.2029),
    'Bangalore': (12.9716, 77.5946), 'Mysore': (12.2958, 76.6394),
    'Thiruvananthapuram': (8.5241, 76.9366), 'Kochi': (9.9312, 76.2673),
    'Bhopal': (23.2599, 77.4126), 'Indore': (22.7196, 75.8577),
    'Mumbai': (19.0760, 72.8777), 'Pune': (18.5204, 73.8567),
    'Imphal': (24.8170, 93.9368), 'Churachandpur': (24.3312, 93.6811),
    'Shillong': (25.5788, 91.8933), 'Tura': (25.5133, 90.2241),
    'Aizawl': (23.7271, 92.7176), 'Lunglei': (22.8906, 92.7299),
    'Kohima': (25.6586, 94.1053), 'Dimapur': (25.9063, 93.7275),
    'Bhubaneswar': (20.2961, 85.8245), 'Cuttack': (20.4625, 85.8828),
    'Ludhiana': (30.9010, 75.8573), 'Amritsar': (31.6340, 74.8723),
    'Jaipur': (26.9124, 75.7873), 'Jodhpur': (26.2389, 73.0243),
    'Gangtok': (27.3389, 88.6065), 'Namchi': (27.1691, 88.3582),
    'Chennai': (13.0827, 80.2707), 'Coimbatore': (11.0168, 76.9558),
    'Hyderabad': (17.3850, 78.4867), 'Warangal': (17.9689, 79.5941),
    'Agartala': (23.8315, 91.2868), 'Udaipur_Tripura': (23.5350, 91.4827),
    'Lucknow': (26.8467, 80.9462), 'Kanpur': (26.4499, 80.3319),
    'Dehradun': (30.3165, 78.0322), 'Haridwar': (29.9457, 78.1642),
    'Kolkata': (22.5726, 88.3639), 'Siliguri': (26.7271, 88.3953)
}

CITIES = list(CITIES_COORDS.keys())

# Let's make Lat grids = 8, Lon grids = 7 to perfectly cover 56 grids for 56 cities.
LAT_GRIDS = 8
LON_GRIDS = 7

CITY_TO_GRID = {city: (i // LON_GRIDS + 1, i % LON_GRIDS + 1) for i, city in enumerate(CITIES)}
GRID_TO_CITY = {v: k for k, v in CITY_TO_GRID.items()}

# Mapping for Folium HeatMap (Center of India)
LAT_MIN, LAT_MAX = 8.4, 37.6
LON_MIN, LON_MAX = 68.7, 97.2

SEQ_LEN = 12
START_DATE = "'2020-01-01'"
START_SELECT_DATE = "'2020-02-01'"
END_DATE = "'2022-12-31'"
TRAIN_VAL_DATE = "'2022-01-01'"
VAL_TEST_DATE = "'2022-07-01'"

################################################################### Functions ###################################################################

def city2grid(cities):
    x, y = [], []
    for city in cities:
        coords = CITY_TO_GRID.get(city, (-1, -1))
        x.append(coords[0])
        y.append(coords[1])
    return np.array(x), np.array(y)

def coord2grid(lats, longs):
    return city2grid(lats)

def grid2coord(x, y):
    city = GRID_TO_CITY.get((x, y), "Unknown")
    return CITIES_COORDS.get(city, (0, 0))

LAT_BINS = np.zeros(LAT_GRIDS+1)
LON_BINS = np.zeros(LON_GRIDS+1)
DIFF_LAT = 0
DIFF_LON = 0

################################################################### LSTM model ###################################################################

DROP_P = 0.5
KERNEL_SIZE = 3
HIDDEN_DIM = 64

################################################################### Training ###################################################################

DEVICE = 'cpu'
BCE_WEIGHTS = [1, 30]
RANDOM_SEED = 42
TRAIN_BATCH_SIZE = 16
LEARNING_RATE = 3e-4
N_EPOCHS = 10
SAVE = True
MODEL_SAVE_PATH = PROJECT_DIR + '/Data/ModelWeights'
CLASS_THRESH = 0.5
MULTIPLY_FACTOR = 0.3
