"""Verify independent-game selection without reading the real archives."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree.ElementTree import fromstring
from pifw_moderu_seisei import high_dan_games

class ExpandedGamesTests(unittest.TestCase):
    def test_nested_unique_selection_and_per_player_limit(self):
        players=[dict(player=p, achievement_date='2020-01-01',zip_filename=p+'.zip') for p in ('A','B')]
        rows=[dict(source_player=p,game_id=p+str(i),game_date='2019-01-01',member=p+str(i))
              for p in ('A','B') for i in range(4)]
        rows.append(rows[1].copy())
        def xml(member):
            p=member[0]; rank=18 if p=='A' else 19
            return fromstring(f'<mjloggm><UN n0="{p}" dan="{rank},16,16,16" /></mjloggm>')
        class Archive:
            def read(self,member): return member
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            with (directory/'logs_manifest.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            with patch('pifw_moderu_seisei.cached_zip',return_value=Archive()), patch('pifw_moderu_seisei.read_xml',side_effect=xml):
                picked=high_dan_games(directory,players,{'A0','B0'},6,42,
                                      per_player_limit=3,required_ids={'A3','B3'})
                ids={r['game_id'] for r in picked}
                self.assertEqual(len(ids),6)
                self.assertTrue({'A3','B3'} <= ids)
                self.assertFalse(ids & {'A0','B0'})
                self.assertEqual(sum(r['starting_rank_code']==18 for r in picked),3)
                with self.assertRaises(ValueError):
                    high_dan_games(directory,players,set(),6,42)
                with self.assertRaises(ValueError):
                    high_dan_games(directory,players,set(),6,42,per_player_limit=3,required_ids={'missing'})

class DatasetCacheTests(unittest.TestCase):
    def test_cache_resume_shuffle_and_chunks_preserve_rows(self):
        import numpy as np
        from pifw_dataset_cache import cached_dataset, shuffled_cases, tensor_chunks
        from pifw_tehai_yosoku import SCHEMA
        samples=[(np.full((3,390),i,dtype=np.uint8),np.full((3,34),i,dtype=np.uint8),i) for i in range(4)]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            path=root/'g.csv'; path.write_text('source')
            meta=root/'g.meta.csv'; meta.write_text('metadata')
            paths=[(path,meta,dict(game_id='g',training_rows=1))]
            with patch('pifw_moderu_seisei.examples',return_value=iter(samples)) as extract:
                x,y,e=cached_dataset(paths,{'g'},'counts',SCHEMA,root/'cache')
                self.assertEqual(extract.call_count,1)
            np.testing.assert_array_equal(x,np.asarray([v[0] for v in samples]))
            with patch('pifw_moderu_seisei.examples',side_effect=AssertionError('Cache should resume')):
                x,y,e=cached_dataset(paths,{'g'},'counts',SCHEMA,root/'cache')
            order=np.array([3,1,0,2])
            sx,sy=shuffled_cases(x,y,order,root/'cache')
            np.testing.assert_array_equal(sx,x[order])
            blocks=list(tensor_chunks(sx.reshape(-1,390),sy.reshape(-1,34),5))
            np.testing.assert_array_equal(np.concatenate([v[0] for v in blocks]),sx.reshape(-1,390))
            np.testing.assert_array_equal(np.concatenate([v[1] for v in blocks]),sy.reshape(-1,34))
            # A changed source must invalidate both the combined and shuffled arrays.
            path.write_text('changed source contents')
            updated=[(v[0]+10,v[1]+10,v[2]) for v in samples]
            with patch('pifw_moderu_seisei.examples',return_value=iter(updated)) as extract:
                nx,ny,ne=cached_dataset(paths,{'g'},'counts',SCHEMA,root/'cache')
                self.assertEqual(extract.call_count,1)
            np.testing.assert_array_equal(nx,np.asarray([v[0] for v in updated]))
            nsx,nsy=shuffled_cases(nx,ny,order,root/'cache')
            np.testing.assert_array_equal(nsx,nx[order])
            np.testing.assert_array_equal(nsy,ny[order])

if __name__=='__main__': unittest.main()
