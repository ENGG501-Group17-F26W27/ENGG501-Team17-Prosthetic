# Change these as needed to match the physical setup of the EMGs

SENSORS = {
    1: {"model": "avanti", "where": "?"},
    2: {"model": "avanti", "where": "?"},
    3: {"model": "avanti", "where": "?"},
    5: {"model": "avanti", "where": "?"},
    12: {"model": "galileo", "where": "?"},
}

EMG_ORDER = [1, 2, 3, 5, 12]

MAINS_HZ = 60

# Setup used for Trial_2 and Trial_3 (2026-11-12): five single-channel Avanti sensors
# plus two Quattro sensors (9 and 10) with 4 EMG channels each, 13 EMG channels in total.
# Sensor 12 (Galileo) from Trial_1 is no longer used.
SENSORS_V2 = {
    1: {"model": "avanti", "where": "?"},
    2: {"model": "avanti", "where": "?"},
    3: {"model": "avanti", "where": "?"},
    4: {"model": "avanti", "where": "?"},
    5: {"model": "avanti", "where": "?"},
    9: {"model": "quattro", "where": "?"},
    10: {"model": "quattro", "where": "?"},
}
