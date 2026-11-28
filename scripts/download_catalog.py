import argparse,pathlib,requests
URL='https://exoplanetarchive.ipac.caltech.edu/TAP/sync';QUERY='select pl_name,hostname,discoverymethod,disc_year,pl_orbper,pl_rade,pl_masse from ps where pl_name is not null'
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='data/raw/confirmed_planets.csv');a=p.parse_args();r=requests.get(URL,params={'query':QUERY,'format':'csv'},timeout=60);r.raise_for_status();out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(r.content);print('Downloaded catalog metadata:',out,'(not a labeled TCE dataset)')
if __name__=='__main__':main()
