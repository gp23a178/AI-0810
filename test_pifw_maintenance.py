import hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pifw_maintenance_records as records

class MaintenanceTests(unittest.TestCase):
    def test_missing_arrays_do_not_get_created_when_host_volume_is_low(self):
        from pifw_dataset_cache import cached_dataset
        from pifw_tehai_yosoku import SCHEMA
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'g.csv';p.write_text('source');meta=root/'g.meta.csv';meta.write_text('meta')
            with patch('pifw_maintenance_records.shutil.disk_usage',return_value=SimpleNamespace(free=1)),patch('numpy.lib.format.open_memmap') as create:
                with self.assertRaises(OSError):cached_dataset([(p,meta,dict(game_id='g',training_rows=1))],{'g'},'counts',SCHEMA,root/'cache')
                create.assert_not_called()

    def test_archived_cache_metadata_requires_recorded_completed_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'records';(archive/'cache_metadata').mkdir(parents=True)
            marker=root/'cache/dataset_complete.json';target='cache'
            (archive/'cleanup_completed.json').write_text(json.dumps(dict(complete=True)))
            (archive/'cleanup_plan.json').write_text(json.dumps(dict(targets=[dict(kind='cache',path=target)])))
            key=hashlib.sha256(target.encode()).hexdigest()[:12]+'.json'
            expected=dict(ids=['g1','g2'],rows=8)
            (archive/'cache_metadata'/key).write_text(json.dumps(dict(sidecars={'dataset_complete.json':expected})))
            with patch.object(records,'ROOT',root),patch.object(records,'RECORDS',archive):
                self.assertEqual(records.cache_metadata_for_verification(marker),expected)
                self.assertFalse(marker.exists())
                with self.assertRaises(FileNotFoundError):records.cache_metadata_for_verification(root/'other/missing.json')

    def test_completed_model_guard_rejects_missing_saved_variables(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'saved_model').mkdir()
            (root/'model.json').write_text(json.dumps(dict(epochs=12)))
            (root/'history.json').write_text(json.dumps(dict(loss=[1.]*12)))
            (root/'tehai_yosoku.keras').write_bytes(b'model');(root/'saved_model/saved_model.pb').write_bytes(b'graph')
            with self.assertRaises(ValueError):records.completed_model(root)

if __name__=='__main__':unittest.main()
