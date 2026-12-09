"""Import-safe core for the hospital-choice ABM.

This module preserves the original model transition logic while exposing
episode setup and one-timestep advancement for an external environment.
"""

#!/usr/bin/env python
# coding: utf-8

# Copyright 2025. Jungwoo Kim. All rights reserved.<br>
# Complex System Design Laboratory<br>
# Dept. of Industrial & Systems Engineering, KAIST

# # Import Libraries

import numpy as np
import time  # 2026-09-04: run_simulation 구간별 실행시간 profiling을 위한 타이머 모듈
from tqdm import tqdm
import random
import pandas as pd
import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import easydict
from scipy.spatial.distance import euclidean
from scipy.spatial import distance_matrix
from scipy.interpolate import griddata
from scipy.stats import gamma, invgamma
from shapely.geometry import Point, MultiPolygon, Polygon
import geopandas as gpd
import openpyxl
from easydict import EasyDict
from tqdm import tqdm
from sklearn.neighbors import KDTree
from descartes import PolygonPatch
import matplotlib.colors as mcolors
from pyproj import Proj, transform
import seaborn as sns
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

proj_tm_mid = Proj(init='epsg:2097')
proj_wgs84 = Proj(init='epsg:4326')

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
random.seed(4242)


# # Tool Functions

def random_points_in_multipolygon(shape, num_points):
    if isinstance(shape, Polygon):
        min_x, min_y, max_x, max_y = shape.bounds
    else:
        min_x, min_y, max_x, max_y = shape.geoms[0].bounds
        for i in range(1,len(shape.geoms)):
            polygon = shape.geoms[i]
            min_x_i, min_y_i, max_x_i, max_y_i = polygon.bounds
            if min_x_i<min_x:
                min_x = min_x_i
            if min_y_i<min_y:
                min_y = min_y_i
            if max_x_i>max_x:
                max_x = max_x_i
            if max_y_i>max_y:
                max_y = max_y_i
    # 좌표 설정
    points = []
    while len(points) < num_points:
        point = Point(random.uniform(min_x, max_x), random.uniform(min_y, max_y))
        if isinstance(shape, Polygon):
            if shape.contains(point):
                    points.append(point)
        else:
            for i in range(len(shape.geoms)):
                polygon = shape.geoms[i]
                if polygon.contains(point):
                    points.append(point)
            
    return points

# data들은 하나의 directory에 보관

def load_geographic_context(data_dir=".", geography_dir="."):
    global gdf, outside_polygon_mask
    geo_file = str(Path(geography_dir) / 'Korea_shapefiles/TL_SCCO_CTPRVN.shp')
    gdf = gpd.read_file(geo_file, encoding='euc-kr')
    outside_polygon_mask = np.load(Path(data_dir) / "outside_polygon_mask.npy")
    
    gdf.CTP_KOR_NM = [
        '강원',
        '경기',
        '경남',
        '경북',
        '광주',
        '대구',
        '대전',
        '부산',
        '서울',
        '세종',
        '울산',
        '인천',
        '전남',
        '전북',
        '제주',
        '충남',
        '충북'
    ]
    
    # Manual modifications
    
    coords1 = [(126.59156455632241, 37.593011823985485), (126.6512526639701, 37.63798791865732),
               (126.79369544519706, 37.58159385885768), (126.7662043574505, 37.554242375748366),
               (126.7544652746883, 37.41757293948264), (126.66344966004381, 37.35053506629968),
               (126.60996708541704, 37.38718717658724), (126.59156455632241, 37.593011823985485)]
    coords2 = [(126.43121685572747, 37.82986908194544), (126.35057985274231, 37.789565062650894),
               (126.40316813158975, 37.59428252797514), (126.51062866491168, 37.59662373953827),
               (126.5068975008081, 37.78234762310096), (126.43121685572747, 37.82986908194544)]
    polygon1 = Polygon(coords1)
    polygon2 = Polygon(coords2)
    gdf.loc[11,'geometry'] = MultiPolygon([polygon1, polygon2])
    coords1 = [(126.16122307201523, 36.84077447960923), (126.1346055789919, 36.740324711760486),
               (126.17654567314271, 36.71395826078249), (126.23492459115923, 36.71807007755431),
               (126.30206037378963, 36.62590094644257), (126.45646406403513, 36.595210697608685),
               (126.50292188756616, 36.43400816610959), (126.48058601093365, 36.38503110228303),
               (126.54732360572413, 36.2683451886003), (126.52610700099113, 36.167672899104176),
               (126.67649645277267, 36.00923289097959), (126.74156052854424, 36.0119448809583),
               (126.87081796412734, 36.06740464723523), (126.88282411119397, 36.13207402130215),
               (127.04003005195446, 36.13933847885477), (127.12318778724037, 36.06424768168607),
               (127.34009324309051, 36.128979280260644), (127.37649530932696, 36.02288908915842),
               (127.45674606514737, 35.983276216973415), (127.63829543249358, 36.06793987054469),
               (127.63791587136105, 36.06890166403231), (127.59802031438574, 36.21708890108369),
               (127.49257720191125, 36.23795395068193), (127.44871641082584, 36.19672289194393),
               (127.32394583489626, 36.203158372814976), (127.25877186484053, 36.2760505815688),
               (127.28212428234082, 36.414603964631645), (127.20138964906599, 36.44197527604719),
               (127.19378772255222, 36.564812513911036), (127.13437853561463, 36.7067919896922),
               (127.20793603234716, 36.71918904581354), (127.20792754283481, 36.71917583461923),
               (127.20792684751393, 36.71917607776152), (127.20787710929177, 36.71918850565105),
               (127.2078769797854, 36.71919046333673), (127.20787710929177, 36.71918850565105),
               (127.20792754283481, 36.71917583461923), (127.20789089293503, 36.719119287386114),
               (127.22822551880574, 36.708468998779054), (127.22822008391248, 36.70845514952263),
               (127.22822551880574, 36.708468998779054), (127.22823057936279, 36.70846556314337),
               (127.28126367067202, 36.69057059579415), (127.28125389722467, 36.69051337150437),
               (127.28126367067202, 36.69057059579415), (127.28127028658162, 36.69055905464245),
               (127.28529006643944, 36.690671454249056), (127.39951636598008, 36.7992190104284),
               (127.28782886465115, 36.893778879374906), (127.14366362142856, 36.97105116272797),
               (126.90970519398604, 36.90160135376443), (126.8169656460083, 36.8961446522021),
               (126.77958940321619, 36.96680085646616), (126.49675135100698, 37.052811981614845),
               (126.37649095830157, 36.9806341203674), (126.42112642747156, 36.92727201106454),
               (126.32973391103106, 36.81358358482278), (126.30162178982232, 36.82841928228409),
               (126.31328915259776, 36.90549865703278), (126.16122307201523, 36.84077447960923)]
    gdf.loc[15,'geometry'] = Polygon(coords1)

# input: excel file
def load_simulation_inputs(data_dir="."): 
    data_dir = Path(data_dir)
    df_city_info = pd.read_excel(data_dir / "ABM_city_info.xlsx", index_col=0)
    df_hospital_crd = pd.read_excel(data_dir / "ABM_hospital_crd.xlsx", index_col=0)
    return df_city_info, df_hospital_crd

# ABM simulation parameter 입력 함수화
def make_default_parameter_set(df_city_info, df_hospital_crd):
    return EasyDict({
        'max_dt': 100,
        'n_p': 28,
        # 2026-09-28: 신규 cancer patient가 active cancer 상태를 유지하는 timestep 수
        'cancer_duration': 10,
        'df_city_info': df_city_info,
        'df_hospital_crd': df_hospital_crd,
        'target_population_column': 'POPULATION_1',
        'dict_crd_region': {
            'SM': Point(126.9707, 37.5551),
            'YN': Point(129.0415, 35.1151),
            'HN': Point(126.8515, 35.1603),
            'CC': Point(127.4347, 36.3324),
            'GW': Point(128.8961, 37.7644),
        },
        # 2026-12-02: product OHQ spans [1, 4], while PHQ/PRQ use the shared [0, 4] perception scale.
        'max_quality': 4.0,
        'min_quality': 0.0,
        'dict_parameter_initial_PRQ': {
            # 2026-12-02: add a common one-point level shift so relative regional-choice calibration is unchanged.
            'SM': 1.90, 'YN': 1.56, 'HN': 1.31, 'CC': 1.07, 'GW': 1.31,
        },
        # 2026-10-08: PHQ-driven PRQ의 immutable calibrated baseline이다.
        'dict_parameter_phq_driven_PRQ': {
            # 2026-12-02: immutable PHQ-driven PRQ baseline on the new [0, 4] quality scale.
            'SM': 1.90, 'YN': 1.56, 'HN': 1.31, 'CC': 1.07, 'GW': 1.31,
        },
        # 2026-10-06: 별도 계수가 없으면 기존 beta_PQ를 PRQ/PHQ 계수로 공통 사용한다.
        'beta_PRQ': None,
        'beta_PHQ': None,
        # 2026-10-08: PHQ 지역 평균 변화가 mutable PRQ에 반영되는 비율이다.
        'eta_PRQ_from_PHQ': 1.0,
        # 2026-10-08: PHQ-driven PRQ의 baseline 및 choice probability 합 검증을 활성화한다.
        'validate_phq_driven_prq': True,

        # 2026-09-16: Volume-Outcome Relationship (VOR) parameters
        'vor_K' : 5,
        'gamma_alpha' : 2.0,
        'gamma_beta' : 2.0,
        # 2026-09-18: 기본 VOR 최대 효과와 half-saturation 기준(실제 적용 시 병원 수로 재계산)
        'Q_vmax' : 1.0,
        'S_half' : 1 / 47,
        # 2026-10-01: 병원 투자 action의 지연된 품질개선 효과 parameters
        # 현재 action을 포함한 최근 action_effect_K개 timestep을 inverse-gamma 가중합한다.
        'action_effect_K': 10,
        'action_inv_gamma_alpha': 3.0,
        'action_inv_gamma_beta': 8.0,
        'Q_amax': 1.0,

        'sigma_PHQ': 0.02,
        'sigma_PRQ': 0.02,
        'beta_PQ': 10.62,
        'beta_d': 20.30,
        'delta': 1.85,
        'pi': 1.0,
        'mu_scale': 0.3,
        'mu_recog': 0.9,
        'sigma_recog': 0.05,
        'n_s': 10,
        'n_c': 50,
        'sigma_wom': 0.01,
        'mu_hc': 0.32, # test
        'lambda_c': 15, # test
        'mu_hs': 0.2,
        'lambda_s': 15, # test
        'mu_rc': 0.32, # test
        'mu_rs': 0.1,
        'mu_rn': 0.1,
        'wom_update_mode': 'synchronous_vectorized',
        'gamma_c': 1.0,
        'gamma_s': 1.0,
        'sigma_ip': 0.05,
        # 2026-11-24: hospital IPP accuracy and update frequency; coverage remains controlled independently by gamma_c/gamma_s.
        'alpha_ipp': 1,
        'ipp_interval': 1,
        'prov_type': 2})
    
class Simulation:
    def __init__(self, parameter_set):
        self.parameter_set = parameter_set
        self.df_city_info = parameter_set.df_city_info
        self.df_hospital_crd = parameter_set.df_hospital_crd

        self.num_population = sum(self.parameter_set.df_city_info[self.parameter_set.target_population_column])
        self.num_hospital = sum(self.parameter_set.df_city_info['NUM_HOSPITAL'])

        self.arr_population_PHQ = np.full((self.num_population,self.num_hospital), -1.0)
        self.arr_population_PRQ = np.full((self.num_population,len(self.parameter_set.dict_parameter_initial_PRQ)), -1.0)
        self.arr_population_choice_prob = np.zeros((self.num_population,self.num_hospital))  # [2026-09-07 calculate choice probability]: Simulation-level choice probability 공유 배열
        self.arr_population_CancerOrNot = np.full(self.num_population, False)
        self.arr_population_initial_PRQ = None
        self.arr_population_choice_prob_region_by_region = None
        self.last_PRQ_delta = None
        self.last_delta_PHQ = None
        # 2026-12-02: retain the actual PHQ state immediately before each WOM/recognition/IPP transition for maximum-based PRQ updates.
        self.phq_before_for_PRQ = None
        self.last_delta_PHQ_for_PRQ = np.zeros_like(self.arr_population_PHQ)
        self.last_delta_PHQ_from_IPP = np.zeros_like(self.arr_population_PHQ)
        self._last_hospital_ipp_dt = None
        self.arr_population_is_new_cancerpatient = np.full(self.num_population, False)
        self.arr_active_cancer_end_dt = np.full(self.num_population, -1, dtype=int)

        # 2026-12-09: retain per-timestep sampled hospital volume for action-scenario analysis and HHI reporting.
        self.arr_hospital_volume = np.zeros(
            (self.parameter_set.max_dt, self.num_hospital), dtype=int
        )

        # 2026-12-09: VOR and action are the only retained multiplicative OHQ components.
        self.vor_OHQ = np.zeros(self.num_hospital)
        # VOR Gamma weights
        lags = np.arange(1, self.parameter_set.vor_K + 1)

        # 2026-11-09: VOR weights를 inverse-gamma로 변경
        self.vor_weights = invgamma.pdf(
                    lags,
                    a=self.parameter_set.action_inv_gamma_alpha,
                    scale=self.parameter_set.action_inv_gamma_beta
                )

        # 2026-10-01: timestep별 병원 투자 action과 그에 따른 품질개선 효과
        self.arr_hospital_action = np.zeros(
            (self.parameter_set.max_dt, self.num_hospital), dtype=float
        )
        self.action_OHQ = np.zeros(self.num_hospital, dtype=float)

        action_effect_K = int(self.parameter_set.action_effect_K) # time lag
        action_alpha = float(self.parameter_set.action_inv_gamma_alpha) #inverse gamma function의 param
        action_beta = float(self.parameter_set.action_inv_gamma_beta) #inverse gamma function의 param

        # 현재 action을 lag 1로 간주 (k=1) -> 추후 수정 가능
        action_lags = np.arange(1, action_effect_K + 1, dtype=float)
        self.action_effect_weights = invgamma.pdf(action_lags, a=action_alpha, scale=action_beta)
        weight_sum = self.action_effect_weights.sum()
        self.action_effect_weights /= weight_sum # normalization

        self.max_quality = parameter_set.max_quality
        self.min_quality = parameter_set.min_quality

    def initialize(self):
        """
        [ABM 구조 초기화]
        도시ㆍ병원ㆍ환자 agent와 환자 위치, 이웃관계, WOM 연결구조를 생성한다.
        아직 OHQ/PHQ/PRQ의 episode 초기값을 설정하거나 시간을 전진시키지는 않는다.

        Gymnasium 환경에서는 매 reset마다 새 Simulation 객체를 만들어야하므로 이 메서드를
        먼저 호출한다. 환자 위치 생성 등에 기존 seed 생성기를 사용하므로 호출 순서는
        기존 simulation과 동일하게 유지
        """
        self.create_Cities()
        self.create_Hospitals()
        self.create_People()
        self.set_population_regions()  # [2026-09-07 WOM]: N_r 계산에 사용할 person별 region index를 초기화 시 한 번만 생성
        self.set_population_WOM_arrays()  # [2026-09-07 WOM]: Simulation-level WOM 계산용 neighbor edge 배열 초기화

    def execute(self):
        self.prepare_episode()
        self.run_simulation()

    def prepare_episode(self):
        """
        [episode 초기 상태 준비]
        initialize()로 만든 agent 구조 위에 초기 OHQ, PHQ, PRQ와 archive의 t=0 상태를
        설정한다. 
        Gymnasium의 reset()시 초기 observation을 반환하도록 하기위함
        """
        self.set_OHQ()
        self.set_person_initial_perception()
        self.store_initial_snapshot()
        self.create_Archive()

    def store_initial_snapshot(self):
        """Store copies of the pre-transition episode state without changing post-transition archives."""
        # 2026-12-02: preserve a transition-free baseline for scenario and seed comparisons.
        self.initial_OHQ = self.df_Hospital_info['OQ_objective_quality'].to_numpy(dtype=float).copy()
        self.initial_population_PHQ = self.arr_population_PHQ.copy()
        self.initial_population_PRQ = self.arr_population_PRQ.copy()
        self.initial_population_choice_prob = self.arr_population_choice_prob.copy()
        self.initial_vor_OHQ = self.vor_OHQ.copy()
        self.initial_action_OHQ = self.action_OHQ.copy()

    def create_Cities(self):
        self.arr_City_NM = self.df_city_info.SIDO_NM.values
        self.arr_City = np.array([])

        for idx_city in range(len(self.arr_City_NM)):
            nm_city = self.arr_City_NM[idx_city]
            df_city_parameter = self.df_city_info.loc[self.df_city_info.SIDO_NM == nm_city]
            parameter_set_city = EasyDict({
                'idx_city' : idx_city,
                'nm_city' : nm_city,

                'population_real' : df_city_parameter.POPULATION_REAL.values[0],
                'num_population' : df_city_parameter[self.parameter_set.target_population_column].values[0],
                'num_hospital' : df_city_parameter.NUM_HOSPITAL.values[0],
                'nm_region' : df_city_parameter.REGION.values[0],
                })
            self.arr_City = np.append(self.arr_City, City(parameter_set_city))
    
    def create_Hospitals(self):
        self.arr_Hospital = np.array([])
        self.df_Hospital_info = pd.DataFrame({'idx_hospital' : range(self.df_city_info.NUM_HOSPITAL.sum())})
        self.df_Hospital_info['nm_city'] = ''
        self.df_Hospital_info['idx_city'] = 0
        self.df_Hospital_info['coord'] = Point(0,0)
        self.df_Hospital_info['OQ_objective_quality'] = -1.0

        idx_hospital = 0
        self.idx_hospital_in_region = [[],[],[],[],[]]

        for idx_city in range(len(self.arr_City_NM)):
            nm_city = self.arr_City_NM[idx_city]
            df_hospital_crd_city = self.df_hospital_crd.loc[self.df_hospital_crd.SIDO_NM == nm_city]
            arr_idx_hospital_incity = np.array([], dtype=int)

            for idx_hospital_incity in range(self.arr_City[idx_city].num_hospital):
                nm_hospital = df_hospital_crd_city.iloc[idx_hospital_incity].INST_NM
                hospital_crd = Point(transform(proj_tm_mid, proj_wgs84, 
                                              df_hospital_crd_city.iloc[idx_hospital_incity].loc['CRD_X'], 
                                              df_hospital_crd_city.iloc[idx_hospital_incity].loc['CRD_Y']))
                parameter_set_hospital = EasyDict({
                    'idx_hospital' : idx_hospital,
                    'nm_hospital' : nm_hospital,
                    'idx_city' : idx_city,
                    'nm_city' : nm_city,
                    'nm_hospital' : nm_hospital,
                    'coord' : hospital_crd
                    })
                self.arr_Hospital = np.append(self.arr_Hospital, Hospital(parameter_set_hospital))
                arr_idx_hospital_incity = np.append(arr_idx_hospital_incity, idx_hospital)

                self.df_Hospital_info.loc[idx_hospital, 'nm_hospital'] = nm_hospital
                self.df_Hospital_info.loc[idx_hospital, 'nm_city'] = nm_city
                self.df_Hospital_info.loc[idx_hospital, 'idx_city'] = idx_city
                self.df_Hospital_info.loc[idx_hospital, 'coord'] = hospital_crd
                idx_hospital += 1

            self.arr_City[idx_city].arr_idx_hospital_incity = arr_idx_hospital_incity
        
        self.df_Hospital_info = pd.merge(self.df_Hospital_info, self.df_city_info[['SIDO_NM', 'REGION']], how='left', left_on = 'nm_city', right_on = 'SIDO_NM')
        region_mapping = {}
        for idx in range(len(self.parameter_set.dict_parameter_initial_PRQ)):
            region_mapping[list(self.parameter_set.dict_parameter_initial_PRQ.keys())[idx]] = idx
        self.df_Hospital_info['idx_REGION'] = self.df_Hospital_info['REGION'].map(region_mapping)

        for idx_REGION in range(len(region_mapping.keys())):
            self.idx_hospital_in_region[idx_REGION] = self.df_Hospital_info.loc[self.df_Hospital_info.idx_REGION == idx_REGION, 'idx_hospital'].values

        # [2026-09-07 calculate choice probability]: choice probability vectorization에 사용할 고정 hospital-region index
        self.arr_hospital_region = self.df_Hospital_info.idx_REGION.values.astype(int)
        self.idx_representative_hospital_by_region = np.array([
            idx_hospital[0] for idx_hospital in self.idx_hospital_in_region
        ])
        self.num_region = len(self.idx_hospital_in_region)
    
    def create_People(self):
        # 2026-12-09: people are represented only by df_Person_info and Simulation-level NumPy state arrays.
        self.df_Person_info = pd.DataFrame({'idx_person' : range(self.df_city_info[self.parameter_set.target_population_column].sum())})
        self.df_Person_info['nm_city'] = ''
        self.df_Person_info['idx_city'] = 0
        self.df_Person_info['coord'] = Point(0,0)
        self.df_Person_info['is_cancerpatient'] = False
        self.df_Person_info['idx_chosen_hospital'] = -1
        self.df_Person_info['idx_region_chosen_hospital'] = -1
        idx_person = 0

        for idx_city in range(len(self.arr_City_NM)):
            nm_city = self.arr_City_NM[idx_city]
            df_city_parameter = self.df_city_info.loc[self.df_city_info.SIDO_NM == nm_city]

            arr_idx_person_incity = np.array([], dtype=int)

            geom_city = gdf.loc[gdf.CTP_KOR_NM == nm_city].iloc[0].geometry
            random_coords = random_points_in_multipolygon(gdf.loc[gdf.CTP_KOR_NM == nm_city].iloc[0].geometry, self.arr_City[idx_city].num_population)
            
            for idx_person_incity in range(self.arr_City[idx_city].num_population):
                ''' # 2026-12-09: retired Person constructor payload; state is now written directly to df_Person_info.
                parameter_set_person = EasyDict({                
                    'idx_person' : idx_person,
                    'is_cancerpatient' : False,
                    'is_new_cancerpatient' : False,
                    
                    'idx_city' :    idx_city,
                    'nm_city' :     nm_city,
                    'coord' :       random_coords[idx_person_incity],
                    'dict_parameter_initial_PRQ' : self.parameter_set.dict_parameter_initial_PRQ,

                    'sigma_PRQ' :   self.parameter_set.sigma_PRQ,

                    'beta_PQ' :     self.parameter_set.beta_PQ,
                    'beta_d' :      self.parameter_set.beta_d,
                    'delta' :       self.parameter_set.delta,
                    'pi' :          self.parameter_set.pi,
                    
                    'df_Hospital_info' : self.df_Hospital_info,
                    'df_Person_info' : self.df_Person_info,
                    'idx_hospital_in_region' : self.idx_hospital_in_region,
                    'arr_hospital_region' : self.arr_hospital_region,
                    'idx_representative_hospital_by_region' : self.idx_representative_hospital_by_region,

                    'arr_population_PHQ' : self.arr_population_PHQ,
                    'arr_population_PRQ' : self.arr_population_PRQ,
                    'arr_population_choice_prob' : self.arr_population_choice_prob,
                    'arr_population_CancerOrNot' : self.arr_population_CancerOrNot,

                    })
                

                '''
                arr_idx_person_incity = np.append(arr_idx_person_incity, idx_person)
                self.df_Person_info.loc[idx_person, 'nm_city'] = nm_city
                self.df_Person_info.loc[idx_person, 'idx_city'] = idx_city
                self.df_Person_info.loc[idx_person, 'coord'] = random_coords[idx_person_incity]
                self.df_Person_info.loc[idx_person, 'is_cancerpatient'] = False
                idx_person += 1
            
            # 각 도시의 인구 idx 넣어주기
            self.arr_City[idx_city].arr_idx_person_incity = arr_idx_person_incity

        self.df_Person_info = pd.merge(self.df_Person_info, 
                                       self.df_city_info[['SIDO_NM', 'REGION']],
                                       how='left', left_on = 'nm_city', right_on = 'SIDO_NM')

    # [2026-09-07 WOM]: N_r의 반복적인 DataFrame region 조회를 대체할 population-level region index
    def set_population_regions(self):
        region_mapping = {region: idx for idx, region in enumerate(self.parameter_set.dict_parameter_initial_PRQ.keys())}
        self.arr_population_region = self.df_Person_info.REGION.map(region_mapping).values
        self.idx_person_by_region = [
            np.where(self.arr_population_region == idx_region)[0]
            for idx_region in range(len(region_mapping))
        ]
        self.num_person_by_region = np.array([len(idx_person) for idx_person in self.idx_person_by_region])



    def create_Archive(self):
        # 2026-12-09: retain only simulation-level aggregates; full person-by-time histories duplicate live state.
        self.achv_mean_hospital_choice_prob = np.zeros((self.parameter_set.max_dt, self.num_hospital))

        self.achv_mean_PHQ = np.zeros((self.parameter_set.max_dt, self.num_hospital))
        self.achv_mean_PRQ = np.zeros((self.parameter_set.max_dt, self.num_region))
        self.achv_regional_mean_choice_prob = np.zeros((self.parameter_set.max_dt, self.num_region, self.num_hospital))
        self.achv_OHQ = np.full((self.parameter_set.max_dt, self.num_hospital), 0.0)
        self.achv_vor_OHQ = np.zeros((self.parameter_set.max_dt, self.num_hospital))
        self.achv_action_OHQ = np.zeros((self.parameter_set.max_dt, self.num_hospital))

        self._record_archive_aggregates(0)


    def update_Archive(self, dt):
        self._record_archive_aggregates(dt)

    def _record_archive_aggregates(self, dt):
        # 2026-12-09: record retained aggregate archives directly from live Simulation-level arrays.
        self.achv_mean_hospital_choice_prob[dt] = self.arr_population_choice_prob.mean(axis=0)
        self.achv_mean_PHQ[dt] = self.arr_population_PHQ.mean(axis=0)
        self.achv_mean_PRQ[dt] = self.arr_population_PRQ.mean(axis=0)
        for idx_region, idx_person in enumerate(self.idx_person_by_region):
            self.achv_regional_mean_choice_prob[dt, idx_region] = self.arr_population_choice_prob[idx_person].mean(axis=0)
        self.achv_OHQ[dt] = self.df_Hospital_info.OQ_objective_quality.values
        self.achv_vor_OHQ[dt] = self.vor_OHQ
        self.achv_action_OHQ[dt] = self.action_OHQ

    # Initial Setting
    def set_OHQ(self):
        # 2026-12-09: reset exactly the VOR and action components of OHQ = (1 + VOR) * (1 + action).
        self.vor_OHQ.fill(0.0)
        self.action_OHQ.fill(0.0)
        self._last_hospital_ipp_dt = None

        # PHQ 기반 PRQ 갱신을 위한 timestep 직전 PHQ 상태 저장
        self.phq_before_for_PRQ = None

        # 초기 VOR는 PHQ/OHQ 없이 초기 PRQ와 지역 거리만으로 만든 가상 과거 선택확률을 사용한다.
        self.calculate_virtual_choice_prob()
        self.VOR_effect(self.parameter_set.Q_vmax, dt=0)
        self.update_total_OHQ()


    def set_person_initial_perception(self):
        # 초기 PHQ : 초기 OHQ 주변 생성
        self.arr_population_PHQ[:] = np.clip(
            self.df_Hospital_info.OQ_objective_quality.values[np.newaxis, :] + np.random.normal(
                0, self.parameter_set.sigma_PHQ, (self.num_population, self.num_hospital)
            ),
            self.min_quality, self.max_quality
        )
        # calibrate된 초기 PRQ 활용
        calibrated_PRQ = np.asarray(
            list(self.parameter_set.dict_parameter_phq_driven_PRQ.values()), dtype=float
        )
        self.arr_population_initial_PRQ = np.broadcast_to(
            calibrated_PRQ[np.newaxis, :], (self.num_population, self.num_region)
        ).copy()
        self.arr_population_initial_PRQ.setflags(write=False)
        self.arr_population_PRQ[:] = self.arr_population_initial_PRQ

        # 좌표 기반 거리 생성 : Shapely Point.distance와 동일한 평면 좌표 거리식을 broadcasting으로 계산
        person_coords = np.array([[coord.x, coord.y] for coord in self.df_Person_info.coord.values])
        hospital_coords = np.array([[coord.x, coord.y] for coord in self.df_Hospital_info.coord.values])
        region_coords = np.array([
            [self.parameter_set.dict_crd_region[region].x, self.parameter_set.dict_crd_region[region].y]
            for region in self.parameter_set.dict_parameter_initial_PRQ.keys()
        ])
        self.arr_distance_effect_hospital = np.exp(
            -self.parameter_set.delta * np.sqrt(
                np.sum((person_coords[:, np.newaxis, :] - hospital_coords[np.newaxis, :, :]) ** 2, axis=2)
            )
        )
        self.arr_distance_effect_region = np.exp(
            -self.parameter_set.delta * np.sqrt(
                np.sum((person_coords[:, np.newaxis, :] - region_coords[np.newaxis, :, :]) ** 2, axis=2)
            )
        )
        # region 거리효과(P, R)를 choice utility에서 사용할 hospital 축(P, H)으로만 매핑
        if self.parameter_set.validate_phq_driven_prq and not np.array_equal(
            self.arr_population_PRQ, self.arr_population_initial_PRQ
        ):
            raise AssertionError("PHQ-driven PRQ must equal its calibrated baseline at episode start.")
        self.calculate_phq_driven_prq_choice_prob_region()

        self.calculate_choice_prob_all()

    def _beta_PRQ(self):
        return self.parameter_set.beta_PQ if self.parameter_set.beta_PRQ is None else self.parameter_set.beta_PRQ

    def _beta_PHQ(self):
        return self.parameter_set.beta_PQ if self.parameter_set.beta_PHQ is None else self.parameter_set.beta_PHQ

    # PHQ-driven PRQ의 P(region) : 최신 PRQ와 기존 지역 거리효과로 매 timestep 계산
    def calculate_phq_driven_prq_choice_prob_region(self):
        """Compute regional probabilities from the current mutable PRQ state."""
        utility_region = (
            self.arr_population_PRQ * self._beta_PRQ()
            + self.arr_distance_effect_region * self.parameter_set.beta_d
        )
        exp_utility_region = np.exp(utility_region)
        self.arr_population_choice_prob_region_by_region = exp_utility_region / np.sum(
            exp_utility_region, axis=1, keepdims=True
        )
        if self.parameter_set.validate_phq_driven_prq and not np.allclose(
            self.arr_population_choice_prob_region_by_region.sum(axis=1), 1.0
        ):
            raise AssertionError("PHQ-driven PRQ regional choice probabilities must sum to one.")

    def update_PRQ_from_PHQ(self, dt=None):
        """Update mutable PRQ from each region's actual before/after maximum PHQ difference."""
        # PRQ uses the realized regional maximum-PHQ difference
        if self.phq_before_for_PRQ is None:
            raise RuntimeError("PHQ state before WOM/IPP is required for maximum-based PRQ updating.")
        previous_PRQ = self.arr_population_PRQ.copy()
        delta_PHQ_by_region = np.zeros((self.num_population, self.num_region))
        phq_before = self.phq_before_for_PRQ
        phq_after = self.arr_population_PHQ
        for idx_region, idx_hospitals in enumerate(self.idx_hospital_in_region):
            idx_hospitals = np.asarray(idx_hospitals, dtype=int)
            if len(idx_hospitals) == 0:
                raise ValueError(
                    f"Cannot update PHQ-driven PRQ: region index {idx_region} has no hospitals."
                )
            # regional maxima before and after the full transition; do not take the maximum hospital-level delta.
            max_before = phq_before[:, idx_hospitals].max(axis=1)
            max_after = phq_after[:, idx_hospitals].max(axis=1)
            delta_PHQ_by_region[:, idx_region] = max_after - max_before
        # retain the unclipped maximum-PHQ increment for diagnostics, then enforce the [0, 4] PRQ scale.
        self.last_PRQ_delta = self.parameter_set.eta_PRQ_from_PHQ * delta_PHQ_by_region
        self.arr_population_PRQ[:] = np.clip(
            previous_PRQ + self.last_PRQ_delta,
            self.min_quality,
            self.max_quality,
        )
        if self.parameter_set.validate_phq_driven_prq:
            calibrated_PRQ = np.asarray(
                list(self.parameter_set.dict_parameter_phq_driven_PRQ.values()), dtype=float
            )
            if not np.array_equal(
                self.arr_population_initial_PRQ,
                np.broadcast_to(calibrated_PRQ[np.newaxis, :], self.arr_population_initial_PRQ.shape),
            ):
                raise AssertionError("Calibrated initial PRQ baseline changed during the episode.")
            expected_PRQ = np.clip(
                previous_PRQ + self.last_PRQ_delta,
                self.min_quality,
                self.max_quality,
            )
            if not np.allclose(self.arr_population_PRQ, expected_PRQ):
                raise AssertionError("PHQ-driven PRQ update does not match the regional delta-PHQ-sum formula.")
            if np.array_equal(self.last_delta_PHQ_for_PRQ, 0.0) and not np.array_equal(
                self.arr_population_PRQ, previous_PRQ
            ):
                raise AssertionError("PRQ changed although no hospital PHQ changed.")

    # 모든 person의 hospital utility를 계산
    def calculate_utility_all(self):
        self.arr_utility_hospital = (
            self.arr_population_PHQ * self._beta_PHQ()
            + self.arr_distance_effect_hospital * self.parameter_set.beta_d
        )

    # 모든 person의 2-stage/standard logit choice probability를 계산
    def calculate_choice_prob_all(self):
        self.calculate_utility_all()
        self.calculate_phq_driven_prq_choice_prob_region()
        self.arr_population_choice_prob_region = (
            self.arr_population_choice_prob_region_by_region[:, self.arr_hospital_region]
        )

        exp_u_hospital = np.exp(self.arr_utility_hospital * self.parameter_set.pi)
        sum_exp_by_region = np.zeros((self.num_population, self.num_region))
        np.add.at(
            sum_exp_by_region,
            (np.arange(self.num_population)[:, np.newaxis], self.arr_hospital_region[np.newaxis, :]),
            exp_u_hospital
        )
        self.arr_population_choice_prob_hospital = (
            exp_u_hospital / sum_exp_by_region[:, self.arr_hospital_region]
        )
        self.arr_population_choice_prob[:] = (
            self.arr_population_choice_prob_region
            * self.arr_population_choice_prob_hospital
        )
        if self.parameter_set.validate_phq_driven_prq and not np.allclose(
            self.arr_population_choice_prob.sum(axis=1), 1.0
        ):
            raise AssertionError("PHQ-driven PRQ hospital choice probabilities must sum to one.")

    # WOM contribution을 계산할 flattened edge 배열 생성
    def set_population_WOM_arrays(self):
        # create WOM edge arrays directly from KDTree results.
        coords_people = np.array([[point.x, point.y] for point in self.df_Person_info.coord.values])
        nearest_neighbors_indices = KDTree(coords_people).query(
            coords_people, k=max(self.parameter_set.n_s, self.parameter_set.n_c), return_distance=False
        )[:, 1:]
        idx_person = np.arange(self.num_population)
        cancer_neighbor = nearest_neighbors_indices[:, :self.parameter_set.n_c]
        susceptible_neighbor = nearest_neighbors_indices[:, :self.parameter_set.n_s]
        coords = self.df_Person_info.coord.values
        cancer_distance = np.array([[coords[i].distance(coords[j]) for j in row] for i, row in enumerate(cancer_neighbor)])
        susceptible_distance = np.array([[coords[i].distance(coords[j]) for j in row] for i, row in enumerate(susceptible_neighbor)])
        self.arr_wom_cancer_source = cancer_neighbor.reshape(-1)
        self.arr_wom_cancer_distance = cancer_distance.reshape(-1)
        self.arr_wom_cancer_target = np.repeat(idx_person, cancer_neighbor.shape[1])
        self.arr_wom_susceptible_source = susceptible_neighbor.reshape(-1)
        self.arr_wom_susceptible_distance = susceptible_distance.reshape(-1)
        self.arr_wom_susceptible_target = np.repeat(idx_person, susceptible_neighbor.shape[1])

    # cancer neighbor의 hospital WOM contribution을 (P, H)로 합산
    def calculate_C_h(self):
        C_h = np.zeros((self.num_population, self.num_hospital))
        source, target = self.arr_wom_cancer_source, self.arr_wom_cancer_target
        hospital = self.df_Person_info.idx_chosen_hospital.values[source]
        valid = self.arr_population_CancerOrNot[source] & ~self.arr_population_CancerOrNot[target] & (hospital >= 0)
        source, target, hospital = source[valid], target[valid], hospital[valid]
        diff = self.arr_population_PHQ[source, hospital] - self.arr_population_PHQ[target, hospital]
        contribution = self.parameter_set.mu_hc * diff * (diff**2 <= self.parameter_set.lambda_c**2) * np.exp(-self.parameter_set.delta * self.arr_wom_cancer_distance[valid])
        np.add.at(C_h, (target, hospital), contribution)

        return C_h
        

    # susceptible neighbor의 hospital WOM contribution을 (P, H)로 합산
    def calculate_S_h(self):
        S_h = np.zeros((self.num_population, self.num_hospital))
        source, target = self.arr_wom_susceptible_source, self.arr_wom_susceptible_target
        valid = ~self.arr_population_CancerOrNot[source] & ~self.arr_population_CancerOrNot[target]
        # valid = ~self.arr_population_CancerOrNot[target]
        source, target = source[valid], target[valid]
        diff = self.arr_population_PHQ[source] - self.arr_population_PHQ[target]
        contribution = self.parameter_set.mu_hs * diff * (diff**2 <= self.parameter_set.lambda_s**2) * np.exp(-self.parameter_set.delta * self.arr_wom_susceptible_distance[valid])[:, np.newaxis]
        np.add.at(S_h, target, contribution)
        # target별 유효 susceptible neighbor 수
        counts = np.zeros(self.num_population, dtype=int)
        np.add.at(counts, target, 1)

        # 합산값을 이웃 수로 나누어 평균 WOM effect로 변환
        has_neighbors = counts > 0
        S_h[has_neighbors] /= counts[has_neighbors, np.newaxis]
        return S_h

    # cancer neighbor의 regional WOM contribution을 (P, R)로 합산
    def calculate_C_r(self):
        C_r = np.zeros((self.num_population, self.num_region))
        source, target = self.arr_wom_cancer_source, self.arr_wom_cancer_target
        region = self.df_Person_info.idx_region_chosen_hospital.values[source]
        valid = self.arr_population_CancerOrNot[source] & ~self.arr_population_CancerOrNot[target] & (region >= 0)
        source, target, region = source[valid], target[valid], region[valid]
        diff = self.arr_population_PRQ[source, region] - self.arr_population_PRQ[target, region]
        contribution = self.parameter_set.mu_rc * diff * (diff**2 <= self.parameter_set.lambda_c**2) * np.exp(-self.parameter_set.delta * self.arr_wom_cancer_distance[valid])
        np.add.at(C_r, (target, region), contribution)

        return C_r

    # susceptible neighbor의 regional WOM contribution을 (P, R)로 합산
    def calculate_S_r(self):
        S_r = np.zeros((self.num_population, self.num_region))
        source, target = self.arr_wom_susceptible_source, self.arr_wom_susceptible_target
        valid = ~self.arr_population_CancerOrNot[source] & ~self.arr_population_CancerOrNot[target]
        # valid = ~self.arr_population_CancerOrNot[target]
        source, target = source[valid], target[valid]
        diff = self.arr_population_PRQ[source] - self.arr_population_PRQ[target]
        contribution = self.parameter_set.mu_rs * diff * (diff**2 <= self.parameter_set.lambda_s**2) * np.exp(-self.parameter_set.delta * self.arr_wom_susceptible_distance[valid])[:, np.newaxis]
        np.add.at(S_r, target, contribution)
        # target별 유효 susceptible neighbor 수
        counts = np.zeros(self.num_population, dtype=int)
        np.add.at(counts, target, 1)

        # 합산값을 이웃 수로 나누어 평균 WOM effect로 변환
        has_neighbors = counts > 0
        S_r[has_neighbors] /= counts[has_neighbors, np.newaxis]
        return S_r

    # 신규 cancer patient의 병원 recognition을 (P,H) 배열에 계산
    def calculate_recognition_all(self, dt):
        """Calculate one-time cancer-patient recognition effects without Person-level math."""
        E_h = np.zeros((self.num_population, self.num_hospital))
        E_r = np.zeros((self.num_population, self.num_region))
        idx_new_patient = np.flatnonzero(self.arr_population_is_new_cancerpatient)
        if len(idx_new_patient) == 0:
            return E_h, E_r

        chosen_hospital = self.df_Person_info.idx_chosen_hospital.to_numpy()[idx_new_patient]
        if np.any(chosen_hospital < 0):
            raise ValueError("New cancer patient must choose a hospital before recognition.")

        objective_quality = self.df_Hospital_info.OQ_objective_quality.to_numpy()
        recognition_noise_h = np.random.normal(0, self.parameter_set.sigma_recog, len(idx_new_patient))
        E_h[idx_new_patient, chosen_hospital] = (
            self.parameter_set.mu_recog
            * (objective_quality[chosen_hospital] - self.arr_population_PHQ[idx_new_patient, chosen_hospital])
            + recognition_noise_h
        )
        # recognition 직후 flag 해제
        self.arr_population_is_new_cancerpatient[idx_new_patient] = False
        return E_h, E_r

    # C/S/N 효과를 모두 계산한 뒤 PHQ와 PRQ를 동시에 갱신
    def update_WOM_all(self, dt):
        # reset the per-timestep IPP diagnostic before WOM/recognition creates its PRQ-delivered PHQ delta.
        self.last_delta_PHQ_from_IPP.fill(0.0)
        C_h, S_h = self.calculate_C_h(), self.calculate_S_h()
        C_r, S_r = self.calculate_C_r(), self.calculate_S_r()
        E_h, E_r = self.calculate_recognition_all(dt)

        PHQ_upper_bound = self.max_quality
        previous_PHQ = self.arr_population_PHQ.copy()
        phq_update_without_wom_noise = previous_PHQ + C_h + S_h + E_h
        self.last_delta_PHQ_for_PRQ = (
            np.clip(phq_update_without_wom_noise, self.min_quality, PHQ_upper_bound)
            - previous_PHQ
        )
        new_PHQ = np.clip(
            phq_update_without_wom_noise + np.random.normal(0, self.parameter_set.sigma_wom, self.arr_population_PHQ.shape),
            self.min_quality, PHQ_upper_bound
        )
        new_PRQ = np.clip(
            self.arr_population_PRQ + C_r + S_r + E_r
            + np.random.normal(0, self.parameter_set.sigma_wom, self.arr_population_PRQ.shape),
            self.min_quality, self.max_quality
        )
        self.last_delta_PHQ = new_PHQ - previous_PHQ
        self.arr_population_PHQ[:], self.arr_population_PRQ[:] = new_PHQ, new_PRQ

    # 종료 timestep(dt)에 도달한 환자는 cancer 상태를 해제
    def expire_active_cancerpatients(self, dt):
        """Return people whose active cancer duration has ended to the candidate pool."""
        idx_expired = np.flatnonzero(
            (self.arr_active_cancer_end_dt >= 0)
            & (self.arr_active_cancer_end_dt <= dt)
        )
        if len(idx_expired) == 0:
            return

        self.arr_population_CancerOrNot[idx_expired] = False
        self.arr_population_is_new_cancerpatient[idx_expired] = False
        self.arr_active_cancer_end_dt[idx_expired] = -1
        self.df_Person_info.loc[
            self.df_Person_info.idx_person.isin(idx_expired), 'is_cancerpatient'
        ] = False

    # 암환자 병원 선택
    def choose_hospital(self, idx_person):
        idx_hospital = np.random.choice(self.num_hospital, p=self.arr_population_choice_prob[idx_person])
        person_mask = self.df_Person_info.idx_person == idx_person
        self.df_Person_info.loc[person_mask, 'idx_chosen_hospital'] = idx_hospital
        self.df_Person_info.loc[person_mask, 'idx_region_chosen_hospital'] = self.arr_hospital_region[idx_hospital]

    # 매 timestep마다 신규 암환자를 지정하고 병원 선택을 수행
    def designate_new_cancerpatient(self, dt):
        # 현재 active 암환자가 아닌 사람만 후보
        idx_candidate = np.flatnonzero(~self.arr_population_CancerOrNot)
        if len(idx_candidate) < self.parameter_set.n_p:
            raise ValueError(
                f"Not enough non-active cancer candidates at dt={dt}: "
                f"need {self.parameter_set.n_p}, found {len(idx_candidate)}."
            )
        self.idx_new_patient = np.random.choice(
            idx_candidate, size=self.parameter_set.n_p, replace=False
        )
        for idx_person in self.idx_new_patient:
            self.choose_hospital(idx_person)
            self.arr_population_CancerOrNot[idx_person] = True
            self.arr_active_cancer_end_dt[idx_person] = dt + self.parameter_set.cancer_duration
        self.arr_population_is_new_cancerpatient[self.idx_new_patient] = True
        
        self.df_Person_info.loc[self.df_Person_info.idx_person.isin(self.idx_new_patient), 'is_cancerpatient'] = True

    # 전체 simluation (using advance_one_timestep)
    def run_simulation(self):
        for dt in tqdm(range(self.parameter_set.max_dt)):
            self.advance_one_timestep(dt)
    
    # 초기 VOR을 위한 virtual volume 형성
    def calculate_virtual_choice_prob(self):
        """Create the fixed pseudo-history used only before enough observed choices exist."""
        initial_PRQ = np.asarray(
            list(self.parameter_set.dict_parameter_phq_driven_PRQ.values()), dtype=float
        )
        person_coords = np.array([[coord.x, coord.y] for coord in self.df_Person_info.coord.values])
        region_coords = np.array([
            [self.parameter_set.dict_crd_region[region].x, self.parameter_set.dict_crd_region[region].y]
            for region in self.parameter_set.dict_parameter_initial_PRQ.keys()
        ])
        distance_effect_region = np.exp(-self.parameter_set.delta * np.sqrt(
            np.sum((person_coords[:, np.newaxis, :] - region_coords[np.newaxis, :, :]) ** 2, axis=2)
        ))
        utility_region = initial_PRQ[np.newaxis, :] * self._beta_PRQ() + distance_effect_region * self.parameter_set.beta_d
        exp_utility_region = np.exp(utility_region)
        choice_prob_region = exp_utility_region / np.sum(exp_utility_region, axis=1, keepdims=True)

        # VOR prehistory 전용 : 지역 내 병원 선택은 PHQ/OHQ 없이, hospital distance effect만으로 conditional softmax를 계산
        hospital_coords = np.array([
            [coord.x, coord.y] for coord in self.df_Hospital_info.coord.values
        ])
        distance_effect_hospital = np.exp(-self.parameter_set.delta * np.sqrt(
            np.sum(
                (person_coords[:, np.newaxis, :] - hospital_coords[np.newaxis, :, :]) ** 2,
                axis=2,
            )
        ))
        individual_virtual_choice_prob = np.zeros(
            (self.num_population, self.num_hospital), dtype=float
        )
        for idx_region, idx_hospitals in enumerate(self.idx_hospital_in_region):
            idx_hospitals = np.asarray(idx_hospitals, dtype=int)
            if len(idx_hospitals) == 0:
                raise ValueError(
                    f"Cannot calculate virtual hospital choice: region index {idx_region} has no hospitals."
                )
            virtual_utility = (
                distance_effect_hospital[:, idx_hospitals] * self.parameter_set.beta_d
            )
            exp_virtual_utility = np.exp(virtual_utility)
            conditional_prob = exp_virtual_utility / np.sum(
                exp_virtual_utility, axis=1, keepdims=True
            )
            if not np.allclose(conditional_prob.sum(axis=1), 1.0):
                raise AssertionError(
                    f"Virtual within-region hospital probabilities must sum to one for region {idx_region}."
                )
            individual_virtual_choice_prob[:, idx_hospitals] = (
                choice_prob_region[:, idx_region, np.newaxis] * conditional_prob
            )

        if not np.allclose(individual_virtual_choice_prob.sum(axis=1), 1.0):
            raise AssertionError("Virtual hospital probabilities must sum to one for every person.")
        self.virtual_choice_prob = np.mean(individual_virtual_choice_prob, axis=0)
        if not np.isclose(self.virtual_choice_prob.sum(), 1.0):
            raise ValueError("virtual_choice_prob must sum to one")

        self.prehistory_choice_prob = np.repeat(
            self.virtual_choice_prob[np.newaxis, :], self.parameter_set.vor_K, axis=0
        )

    # VOR effect를 계산하여 OHQ에 반영
    def VOR_effect(self, q_vmax, dt):
        # archive의 dt-1부터 실제 과거를 최신순으로 가져옴
        if dt > 0 and hasattr(self, 'achv_mean_hospital_choice_prob'):
            observed_history = self.achv_mean_hospital_choice_prob[:dt][::-1]
        else:
            observed_history = np.empty((0, self.num_hospital))
        observed_history = observed_history[:self.parameter_set.vor_K]

        # 부족한 과거만 -1, -2, ... 순서의 가상 선택확률로 보충해 항상 vor_K개 history를 구성
        missing = max(0, self.parameter_set.vor_K - len(observed_history))
        pseudo_history = self.prehistory_choice_prob[::-1][:missing]
        history = np.vstack([observed_history, pseudo_history])
        weights = self.vor_weights[:len(history)].copy()
        weights /= weights.sum()
        S_h = np.sum(history * weights[:, np.newaxis], axis=0)
        # VOR는 비누적 성분으로 매 timestep 재계산
        Q_vmax = q_vmax
        S_half = self.parameter_set.S_half
        self.vor_OHQ = Q_vmax * S_h / (S_half + S_h)

    # investment effect를 계산하여 OHQ에 반영
    # 현재는 binary action만 구현
    def investment_effect(self, hospital_action, dt):
        """Calculate the delayed OHQ improvement from current and past actions."""

        # binary action
        action = np.asarray(hospital_action, dtype=float)

        self.arr_hospital_action[dt] = action
        history_length = min(dt + 1, int(self.parameter_set.action_effect_K))
        action_history = self.arr_hospital_action[dt - history_length + 1:dt + 1][::-1]
        weights = self.action_effect_weights[:history_length]
        effective_action = np.sum(action_history * weights[:, np.newaxis], axis=0)
        self.action_OHQ = self.parameter_set.Q_amax * effective_action

    # total OHQ update
    def update_total_OHQ(self):
        new_OHQ = (1.0 + self.vor_OHQ) * (1.0 + self.action_OHQ)
        self.df_Hospital_info["OQ_objective_quality"] = np.clip(
            new_OHQ,
            1.0,
            self.max_quality,
        )

    # Information Provision Policy
    def Information_Provision_Policy(self, dt):
        if self.parameter_set.prov_type == 0:
            return

        # hospital-level IPP
        if self.parameter_set.prov_type != 2:
            raise ValueError("phq_driven_prq supports prov_type 0 (off) or 2 (hospital IPP) only.")

        if self.parameter_set.prov_type == 2:
            try:
                alpha = float(self.parameter_set.alpha_ipp)
            except (TypeError, ValueError) as error:
                raise ValueError("alpha_ipp must be a finite scalar between 0 and 1.") from error
            interval = self.parameter_set.ipp_interval
    
            if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
                raise ValueError("alpha_ipp must be a finite scalar between 0 and 1.")
            if isinstance(interval, bool) or not isinstance(interval, (int, np.integer)) or interval <= 0:
                raise ValueError("ipp_interval must be a positive integer.")
            # unscheduled or zero-accuracy hospital IPP must not sample people or consume random draws.
            if alpha == 0.0 or (dt + 1) % interval != 0:
                return
            # prevent the same timestep's hospital IPP delta from being delivered to PRQ twice.
            if self._last_hospital_ipp_dt == dt:
                return

        # gamma 만큼의 인구만 IPP의 영향 받음
        all_person_index = np.arange(self.num_population)
        is_new_patient = np.zeros(self.num_population, dtype=bool)
        is_new_patient[self.idx_new_patient] = True
        idx_susceptible = all_person_index[~is_new_patient]
        idx_susceptible_info_prov = np.random.choice(
            idx_susceptible,
            size=int(np.round(len(idx_susceptible) * self.parameter_set.gamma_s)),
            replace=False,
        )
        idx_patient_info_prov = np.random.choice(
            self.idx_new_patient,
            size=int(np.round(len(self.idx_new_patient) * self.parameter_set.gamma_c)),
            replace=False,
        )
        idx_info_prov = np.concatenate((idx_susceptible_info_prov, idx_patient_info_prov))

        # Hospital-level IPP
        if self.parameter_set.prov_type == 2:
            current_ohq = self.df_Hospital_info['OQ_objective_quality'].to_numpy(dtype=float)
            previous_PHQ_ipp = self.arr_population_PHQ[idx_info_prov, :].copy()
            updated_PHQ_ipp = previous_PHQ_ipp + alpha * (
                current_ohq[np.newaxis, :] - previous_PHQ_ipp
            )
            np.clip(
                updated_PHQ_ipp,
                self.min_quality,
                self.max_quality,
                out=updated_PHQ_ipp,
            )
            self.arr_population_PHQ[idx_info_prov, :] = updated_PHQ_ipp
            delta_PHQ_ipp = updated_PHQ_ipp - previous_PHQ_ipp
            self.last_delta_PHQ_from_IPP[idx_info_prov, :] = delta_PHQ_ipp
            self.last_delta_PHQ_for_PRQ[idx_info_prov, :] += delta_PHQ_ipp
            self._last_hospital_ipp_dt = dt

    # gym과 호환을 위한 one step transition function
    def advance_one_timestep(self, dt, hospital_action=None):
        if hospital_action is None:
            hospital_action = np.zeros(self.num_hospital, dtype=float)

        # timestep 시작 시 종료자를 먼저 해제한 뒤, non-active 후보 중 신규 cancer patient를 지정
        self.expire_active_cancerpatients(dt)
        
        self.designate_new_cancerpatient(dt)

        # VOR OHQ를 먼저 확정한 뒤 hospital WOM/recognition으로 PHQ를 갱신한다.
        self.VOR_effect(self.parameter_set.Q_vmax, dt)
        # 병원 action의 효과를 반영한다.
        self.investment_effect(hospital_action, dt)
        self.update_total_OHQ()

        # WOM/recognition으로 PHQ를 갱신
        self.phq_before_for_PRQ = self.arr_population_PHQ.copy()
        self.update_WOM_all(dt)

        if self.parameter_set.prov_type > 0:
            self.Information_Provision_Policy(dt)
                    
        # PHQ 갱신 뒤 PRQ를 누적 갱신하며, 이 PRQ는 다음 timestep choice에 반영
        self.update_PRQ_from_PHQ(dt)

        self.calculate_choice_prob_all()
        self.update_Archive(dt)
        return


class City:
    def __init__(self, parameter_set):
        self.parameter_set = parameter_set
        self.idx = parameter_set.idx_city
        self.nm_region = parameter_set.nm_region
        self.nm = parameter_set.nm_city
        
        self.num_population_real = parameter_set.population_real
        self.num_population = parameter_set.num_population
        self.num_cancer_susceptible = self.num_population

        self.num_hospital = parameter_set.num_hospital

        self.coord_centroid = Point(0,0)

        self.arr_idx_person_incity = np.array([])
        self.arr_idx_hospital_incity = np.array([])

class Hospital:
    def __init__(self, parameter_set):
        self.parameter_set = parameter_set
        self.idx_city = -1
        self.nm_city = ""
        self.nm_hospital = ""

        self.coord = parameter_set.coord

