import math

# Legacy CSV headers stay compatible with archived observations.
LEAGUE_CONFIGS = {'nba': {'key': 'nba',
         'champ_id': '2935701',
         'short_name': 'NBA 2K26 CyberLeague',
         'quarter_length': 12.0,
         'close_min': 36.0,
         'decision_min': 35,
         'pace_pts_per_min': 4.37,
         'barem_ranges': [('160 Or Less', 0.0, 160.5),
                          ('161-170', 160.5, 170.5),
                          ('171-180', 170.5, 180.5),
                          ('181-190', 180.5, 190.5),
                          ('191-200', 190.5, 200.5),
                          ('201-210', 200.5, 210.5),
                          ('211-220', 210.5, 220.5),
                          ('221-230', 220.5, 230.5),
                          ('231+', 230.5, 999.0)],
         'barem_odd_cols': {'160 Or Less': 'odds_160_or_less',
                            '161-170': 'odds_161_170',
                            '171-180': 'odds_171_180',
                            '181-190': 'odds_181_190',
                            '191-200': 'odds_191_200',
                            '201-210': 'odds_201_210',
                            '211-220': 'odds_211_220',
                            '221-230': 'odds_221_230',
                            '231+': 'odds_231_plus'},
         'barem_prob_cols': {'160 Or Less': 'model_prob_160_or_less',
                             '161-170': 'model_prob_161_170',
                             '171-180': 'model_prob_171_180',
                             '181-190': 'model_prob_181_190',
                             '191-200': 'model_prob_191_200',
                             '201-210': 'model_prob_201_210',
                             '211-220': 'model_prob_211_220',
                             '221-230': 'model_prob_221_230',
                             '231+': 'model_prob_231_plus'},
         'files': {'log_seed': 'symmetry_analysis_log.csv',
                   'log_runtime': 'runtime_symmetry_log.csv',
                   'log_cloud': 'cloud_symmetry_backup.csv',
                   'matches_seed': 'matches_data.csv',
                   'matches_runtime': 'runtime_matches_data.csv',
                   'matches_cloud': 'cloud_matches_backup.csv',
                   'state_file': 'live_matches_state.json',
                   'ts_file': 'last_log_timestamps.json'},
         'default_barem': '201-210',
         'min_clean_gid': 770265000},
 'nba2k27': {'key': 'nba2k27',
             'champ_id': '3125701',
             'short_name': 'NBA 2K27 CyberLeague',
             'quarter_length': 12.0,
             'close_min': 36.0,
             'decision_min': 35,
             'pace_pts_per_min': 4.35,
             'barem_ranges': [('160 Or Less', 0.0, 160.5),
                              ('161-170', 160.5, 170.5),
                              ('171-180', 170.5, 180.5),
                              ('181-190', 180.5, 190.5),
                              ('191-200', 190.5, 200.5),
                              ('201-210', 200.5, 210.5),
                              ('211-220', 210.5, 220.5),
                              ('221-230', 220.5, 230.5),
                              ('231+', 230.5, 999.0)],
             'barem_odd_cols': {'160 Or Less': 'odds_160_or_less',
                                '161-170': 'odds_161_170',
                                '171-180': 'odds_171_180',
                                '181-190': 'odds_181_190',
                                '191-200': 'odds_191_200',
                                '201-210': 'odds_201_210',
                                '211-220': 'odds_211_220',
                                '221-230': 'odds_221_230',
                                '231+': 'odds_231_plus'},
             'barem_prob_cols': {'160 Or Less': 'model_prob_160_or_less',
                                 '161-170': 'model_prob_161_170',
                                 '171-180': 'model_prob_171_180',
                                 '181-190': 'model_prob_181_190',
                                 '191-200': 'model_prob_191_200',
                                 '201-210': 'model_prob_201_210',
                                 '211-220': 'model_prob_211_220',
                                 '221-230': 'model_prob_221_230',
                                 '231+': 'model_prob_231_plus'},
             'files': {'log_seed': 'nba2k27_symmetry_log.csv',
                       'log_runtime': 'runtime_nba2k27_symmetry_log.csv',
                       'log_cloud': 'cloud_nba2k27_symmetry_backup.csv',
                       'matches_seed': 'nba2k27_matches_data.csv',
                       'matches_runtime': 'runtime_nba2k27_matches_data.csv',
                       'matches_cloud': 'cloud_nba2k27_matches_backup.csv',
                       'state_file': 'nba2k27_live_matches_state.json',
                       'ts_file': 'nba2k27_last_log_timestamps.json'},
             'default_barem': '201-210',
             'min_clean_gid': 770000000},
 'euro': {'key': 'euro',
          'champ_id': '2983166',
          'short_name': 'NBA 2K26 Cyber Euro League',
          'quarter_length': 10.0,
          'close_min': 30.0,
          'decision_min': 29,
          'pace_pts_per_min': 3.63,
          'barem_ranges': [("131'den Az", 0.0, 130.5),
                           ('131-140', 130.5, 140.5),
                           ('141-150', 140.5, 150.5),
                           ('151-160', 150.5, 160.5),
                           ('161-170', 160.5, 170.5),
                           ("170'den Fazla", 170.5, 999.0)],
          'barem_odd_cols': {"131'den Az": 'odds_130_or_less',
                             '131-140': 'odds_131_140',
                             '141-150': 'odds_141_150',
                             '151-160': 'odds_151_160',
                             '161-170': 'odds_161_170',
                             "170'den Fazla": 'odds_171_plus'},
          'barem_prob_cols': {"131'den Az": 'model_prob_130_or_less',
                              '131-140': 'model_prob_131_140',
                              '141-150': 'model_prob_141_150',
                              '151-160': 'model_prob_151_160',
                              '161-170': 'model_prob_161_170',
                              "170'den Fazla": 'model_prob_171_plus'},
          'files': {'log_seed': 'euro_symmetry_log.csv',
                    'log_runtime': 'runtime_euro_symmetry_log.csv',
                    'log_cloud': 'cloud_euro_symmetry_backup.csv',
                    'matches_seed': 'euro_matches_data.csv',
                    'matches_runtime': 'runtime_euro_matches_data.csv',
                    'matches_cloud': 'cloud_euro_matches_backup.csv',
                    'state_file': 'euro_live_matches_state.json',
                    'ts_file': 'euro_last_log_timestamps.json'},
          'default_barem': '141-150',
          'min_clean_gid': 771090000}}

def get_league_config(league: str = "nba") -> dict:
    return LEAGUE_CONFIGS.get(str(league or "nba").lower(), LEAGUE_CONFIGS["nba"])


def get_csv_headers(league: str = "nba") -> list:
    cfg = get_league_config(league)
    b_names = [b[0] for b in cfg["barem_ranges"]]
    return (
        ["game_id", "game_name", "date", "check_time", "current_score"]
        + [cfg["barem_odd_cols"][b] for b in b_names]
        + [cfg["barem_prob_cols"][b] for b in b_names]
        + ["highest_prob_range", "value_range", "best_cluster_name", "best_cluster_prob", "actual_score", "actual_range", "status"]
    )


def get_range_from_score(total: float, league: str = "nba") -> str:
    cfg = get_league_config(league)
    try:
        val = float(total)
        if not math.isfinite(val):
            return cfg["default_barem"]
        total_int = int(round(val))
    except (ValueError, TypeError):
        return cfg["default_barem"]
    for b_name, _, b_hi in cfg["barem_ranges"]:
        if total_int <= b_hi:
            return b_name
    return cfg["barem_ranges"][-1][0]


