"""Frozen paper settings: one source of truth, without a configuration framework."""
from __future__ import annotations
from copy import deepcopy

_CLIENTS = lambda start: [f"client_{i:03d}" for i in range(start, start + 10)]
_DATA = {
 "uci_har": dict(unit="holdout_official", num_classes=6, modalities=["acc","gyro"], encoder_types=["temporal_conv_gru"]*2, train_ids=[1,3,5,6,7,8,11,14,15,16,17,19,21,22,23,25,26,27,28,29,30], test_ids=[2,4,9,10,12,13,18,20,24], dropout=.2,batch_size=64,client_lr=.0002,server_lr=.0002),
 "mhealth": dict(unit="holdout_8_10",num_classes=12,modalities=["acc","gyro","mag","ecg"],encoder_types=["temporal_conv_gru"]*4,train_ids=[1,2,3,4,5,6,7],test_ids=[8,9,10],dropout=.15,batch_size=64,client_lr=.0002,server_lr=.0002),
 "pamap2": dict(unit="holdout_107_108",num_classes=12,modalities=["hand","chest","ankle"],encoder_types=["temporal_conv_gru"]*3,train_ids=[101,102,103,104,105,106],test_ids=[107,108],excluded_ids=[109],dropout=.2,batch_size=64,client_lr=.0001,server_lr=.0001),
 "iemocap": dict(unit="holdout_session_5",num_classes=4,modalities=["audio","video","text"],encoder_types=["conv_gru","gru","gru"],train_ids=[1,2,3,4],test_ids=[5],dropout=.3,batch_size=32,client_lr=.0001,server_lr=.0001), }
for _name, _spec in _DATA.items():
 _spec.update(dataset=_name,q=len(_spec["modalities"]),true_modalities=len(_spec["modalities"]),clients_per_modality=10,partition_seed=42)
 _spec["client_assignments"]={m:_CLIENTS(i*10) for i,m in enumerate(_spec["modalities"])}
_SCHEDULING=dict(config_version="formal-paper-v2",datasets=list(_DATA),formal_discovery_methods=["isodata","kmeans_2","kmeans_3","kmeans_4","gmm_bic"],training_conditions=["random","kmeans_2","kmeans_3","kmeans_4","gmm_bic","isodata"],seeds=[101,202,303],rounds=200,eval_every=10,q_max=8,fusion_protocol="dynamic-discovered-group-slots-v1",scheduling_multipliers=[1,2,3],training_defaults={"weight_decay":.0001,"max_grad_norm":5.,"panel_seed":90210})
_D2D=dict(config_version="d2d-physical-links-3.2",discovery="isodata",scheduling_multipliers=[1,2,3],seeds=[101,202,303],rounds=200,policies=["ours_no_d2d","load_balance","hdc","ours_d2d"],f_hz={"low":3e8,"high":2e9},topology={"bs_xy_m":[0.,0.],"cluster_center_distance_m":[1004.,1996.],"local_disk_radius_m":4.,"sampling":"area_uniform_disk"},client_server={"reference_distance_m":1.,"reference_gain_db":-30.,"path_loss_exponent":2.,"noise_psd_dbm_hz":-174.,"fading":"rayleigh_power_exp1_per_round","allocation":"equal_fdma_among_active_links","uplink":{"bandwidth_hz":4e8,"transmit_power_w":.2},"downlink":{"bandwidth_hz":4e8,"transmit_power_w":1.}},d2d={"radius_m":4.,"transmit_power_dbm":10.,"carrier_frequency_hz":60e9,"bandwidth_hz":2.16e9,"half_power_beamwidth_rad":.3490658503988659,"noise_psd_dbm_hz":-163.,"receiver_gain_linear":1.,"speed_of_light_m_s":299792458.,"path_loss":"free_space","beam_alignment":"perfect_desired_link_spherical_cap"})
DEFAULT_SCHEDULING_CONFIG=DEFAULT_D2D_CONFIG=None
def scheduling_config(path=None):
 if path is not None: raise ValueError("external configuration is not part of the frozen protocol")
 return deepcopy(_SCHEDULING)
def data_configs(names=None): return {n:deepcopy(_DATA[n]) for n in (names or _DATA)}
def d2d_config(path=None):
 if path is not None: raise ValueError("external configuration is not part of the frozen protocol")
 return deepcopy(_D2D)
