import os
import glob
import math
import exifread

def get_exif_gps(img_path):
    """
    Reads EXIF tags using exifread and extracts the GPS latitude and longitude.
    Returns (lat, lon) as floats or None if not found.
    """
    with open(img_path, 'rb') as f:
        tags = exifread.process_file(f, details=False)
        
    if 'GPS GPSLatitude' not in tags or 'GPS GPSLongitude' not in tags:
        return None
        
    lat_val = tags.get('GPS GPSLatitude').values
    lon_val = tags.get('GPS GPSLongitude').values
    lat_ref = tags.get('GPS GPSLatitudeRef').printable
    lon_ref = tags.get('GPS GPSLongitudeRef').printable
    
    def _convert(ratio_list):
        d = float(ratio_list[0].num) / float(ratio_list[0].den)
        m = float(ratio_list[1].num) / float(ratio_list[1].den)
        s = float(ratio_list[2].num) / float(ratio_list[2].den)
        return d + (m / 60.0) + (s / 3600.0)
        
    lat = _convert(lat_val)
    lon = _convert(lon_val)
    
    if lat_ref != 'N':
        lat = -lat
    if lon_ref != 'E':
        lon = -lon
        
    return lat, lon

def find_original_gps(filename):
    """
    Given a processed filename like 'IMG_250923_062403_0000.tif',
    finds the corresponding raw file in the archive and extracts its GPS.
    """
    # e.g. IMG_250923_062403_0000.tif -> IMG_250923_062403_0000
    base = os.path.splitext(os.path.basename(filename))[0]
    
    if not base.startswith("IMG_"):
        return None
        
    search_pattern = f"C:/Users/Lenova/Documents/seg_pest/archive/**/*{base}*.*"
    matches = glob.glob(search_pattern, recursive=True)
    
    for match in matches:
        try:
            gps = get_exif_gps(match)
            if gps:
                return gps
        except Exception as e:
            pass
            
    return None
