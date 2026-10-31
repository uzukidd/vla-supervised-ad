"""Generator UI configuration validation, safe paths and real subprocess lifecycle."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
import threading
import urllib.request
import urllib.error
import subprocess
import shlex
import numpy as np
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from tasks.nuscenes_sam3.python.generator_ui import validated_config,command_for,Generator,initial_config,handler_class,validated_classes,dataset_scenes

SCENES=[{'name':'scene-0103','frames':40,'available':True},{'name':'scene-0916','frames':41,'available':True},
        {'name':'scene-missing','frames':2,'available':False}]
CONFIG={'classes':[{'name':'road','display_name':'道路','color':'#d29b14','prompts':'road','plane':True},{'name':'crosswalk','display_name':'人行横道','color':'#23becd','prompts':'crosswalk | pedestrian crossing','plane':True},
                   {'name':'person','display_name':'行人','color':'#123456','prompts':'person','plane':False}],
        'scenes':['scene-0103'],'samples':1}
BOOT={'classes':CONFIG['classes'],'scenes':SCENES,'defaults':{}}
DEFAULT_FILTER={'algorithm':'none','sor_k':16,'sor_std':2.,'dbscan_eps':1.,'dbscan_min_samples':5,
                'cluster_policy':'significant','min_cluster_size':10,'cluster_ratio':.1}
DEFAULT_TEMPORAL={'enabled':False,'max_time_gap':.75,'depth_tolerance':.75,'depth_relative':.02,
                  'pixel_radius':2,'min_votes':1}


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        versions=patch('tasks.nuscenes_sam3.python.generator_ui.installed_versions',return_value=['v1.0-mini','v1.0-trainval'])
        versions.start();self.addCleanup(versions.stop)

    def test_validation_and_all_scene_estimate(self):
        config,n=validated_config({**CONFIG,'scenes':['scene-0916','scene-0103'],'samples':0},SCENES)
        self.assertEqual(n,81)
        command=command_for(config,Path('/data'),Path('/classes with space.txt'),Path('/output'))
        self.assertIn('crosswalk',command)
        self.assertEqual(command[command.index('--classes-file')+1],'/classes with space.txt')
        self.assertIn('--plane-classes',command)
        self.assertNotIn('person',command)
        self.assertEqual(command[0],sys.executable)
        self.assertEqual(config['point_filter'],DEFAULT_FILTER)
        self.assertEqual(config['occupancy_resolution'],.5)
        self.assertEqual(command[command.index('--occupancy-resolution')+1],'0.5')
        self.assertEqual(command[command.index('--point-filter')+1],'none')
        self.assertNotIn('point_filter',CONFIG)

    def test_boot_defaults_include_disabled_point_filter(self):
        with patch('tasks.nuscenes_sam3.python.generator_ui.CameraFrames') as frames,patch('tasks.nuscenes_sam3.python.generator_ui.parse_class_file',return_value=[('road',['road'])]):
            frames.return_value.frames.return_value=[]
            frames.return_value.tables={'sample_data':{},'sample':{},'scene':{}}
            boot=initial_config(Path('/data'),Path('/classes.txt'))
        self.assertEqual(boot['defaults']['point_filter'],DEFAULT_FILTER)
        self.assertEqual(boot['defaults']['occupancy_resolution'],.5)
        self.assertFalse(boot['defaults']['compute_elevation_fill'])
        self.assertEqual(boot['defaults']['elevation_fill_radius'],2)
        self.assertEqual(boot['defaults']['elevation_fill_max_distance'],80.)

    def test_selected_point_filters_and_command_mapping(self):
        selected={'sor_k':24,'sor_std':1.5,'dbscan_eps':.7,'dbscan_min_samples':7,
                  'cluster_policy':'largest','min_cluster_size':12,'cluster_ratio':.25}
        for algorithm in ('none','sor','dbscan','sor_dbscan'):
            with self.subTest(algorithm=algorithm):
                point_filter={**selected,'algorithm':algorithm}
                config,estimate=validated_config({**CONFIG,'point_filter':point_filter},SCENES)
                self.assertEqual(config['point_filter'],point_filter)
                self.assertEqual(estimate,1)
                command=command_for(config,Path('/data'),Path('/classes.txt'),Path('/output'))
                flags={'--point-filter':algorithm,**{'--'+key.replace('_','-'):str(value) for key,value in selected.items()}}
                for flag,value in flags.items():
                    self.assertEqual(command.count(flag),1)
                    self.assertEqual(command[command.index(flag)+1],value)
                with patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT),tempfile.TemporaryDirectory() as directory:
                    generator=Generator(directory,Path(directory)/'classes.txt',Path(directory)/'jobs')
                    preview=generator.preview({**CONFIG,'point_filter':point_filter})
                self.assertEqual(preview['config']['point_filter'],point_filter)
                self.assertIn('--point-filter '+algorithm,preview['command'])
        config,_=validated_config({**CONFIG,'point_filter':{'algorithm':'sor'}},SCENES)
        self.assertEqual(config['point_filter'],{**DEFAULT_FILTER,'algorithm':'sor'})

    def test_invalid_point_filter_parameters(self):
        invalid=[[],True,'sor',{'algorithm':'unknown'},{'sor_k':0},{'sor_k':1.5},{'sor_k':True},
                 {'sor_std':0},{'sor_std':float('nan')},{'sor_std':float('inf')},{'sor_std':True},
                 {'dbscan_eps':-1},{'dbscan_eps':float('inf')},{'dbscan_min_samples':0},
                 {'dbscan_min_samples':2.5},{'dbscan_min_samples':True},{'cluster_policy':'all'},
                 {'min_cluster_size':0},{'min_cluster_size':1.5},{'cluster_ratio':0},{'cluster_ratio':-.1},
                 {'cluster_ratio':1.1},{'cluster_ratio':float('nan')},{'cluster_ratio':True}]
        for point_filter in invalid:
            with self.subTest(point_filter=point_filter),self.assertRaises(ValueError):
                validated_config({**CONFIG,'point_filter':point_filter},SCENES)

    def test_invalid_names_prompts_scenes_and_parameters(self):
        cases=[{**CONFIG,'scenes':[]},{**CONFIG,'scenes':['scene-missing']},{**CONFIG,'scenes':['unknown']},
               {**CONFIG,'classes':[{'name':'road','prompts':'road\ncar = person','plane':True}]},
               {**CONFIG,'classes':[{'name':'road','prompts':'road','plane':False}]},
               {**CONFIG,'classes':CONFIG['classes']+[CONFIG['classes'][0]]},
               {**CONFIG,'samples':-1},{**CONFIG,'start_index':40},{**CONFIG,'map_resolution':0},
               {**CONFIG,'max_edge':float('nan')},{**CONFIG,'device':'base'},
               {**CONFIG,'occupancy_resolution':0},{**CONFIG,'occupancy_resolution':-0.1},
               {**CONFIG,'occupancy_resolution':float('inf')},{**CONFIG,'occupancy_resolution':True}]
        for raw in cases:
            with self.subTest(raw=raw),self.assertRaises(ValueError):validated_config(raw,SCENES)

    def test_per_run_configuration_results_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):
                generator=Generator(root,root/'original.txt',root/'jobs')
            # Run a harmless child that creates only its declared result and emits one progress line.
            script="from pathlib import Path;import sys;d=Path(sys.argv[1]);(d/'scenes').mkdir(parents=True);(d/'scenes/index.html').write_text('result');print('CAM_FRONT: configured instances=1',flush=True)"
            def command(config,dataset,classes,output):return [sys.executable,'-u','-c',script,str(output)]
            with patch('tasks.nuscenes_sam3.python.generator_ui.command_for',side_effect=command):run=generator.start(CONFIG)
            generator.runs[run['id']]['_thread'].join(timeout=10)
            result=generator.snapshot(generator.runs[run['id']])
            self.assertEqual(result['status'],'completed')
            self.assertIn('configured instances=1',result['log_tail'])
            self.assertTrue(result['result_url'].endswith('/scenes/index.html'))
            self.assertEqual((Path(run['directory'])/'classes.txt').read_text().splitlines()[1],'crosswalk = crosswalk | pedestrian crossing')
            self.assertFalse((root/'original.txt').exists())
            self.assertTrue(generator.result_path(run['id'],'scenes/index.html').is_file())
            with self.assertRaises(FileNotFoundError):generator.result_path(run['id'],'../../classes.txt')
            with self.assertRaises(FileNotFoundError):generator.result_path('unknown','index.html')
            with patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):
                restored=Generator(root,root/'original.txt',root/'jobs')
            self.assertEqual(restored.list_runs()[0]['status'],'completed')

    def test_classes_persist_order_prompts_and_planes_across_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):
                generator=Generator(root,root/'original.txt',root/'jobs')
                rows=[CONFIG['classes'][2],{**CONFIG['classes'][1],'prompts':'crosswalk | zebra crossing'},CONFIG['classes'][0]]
                result=generator.save_classes({'classes':rows})
                saved=root/'jobs/semantic_classes.json'
                self.assertEqual(result['classes_path'],str(saved))
                self.assertEqual(json.loads(saved.read_text())['classes'],rows)
                restored=Generator(root,root/'original.txt',root/'jobs')
                self.assertEqual(restored.bootstrap['classes'],rows)
                self.assertEqual(restored.preview({**CONFIG,'classes':rows})['config']['classes'],rows)
                with patch('tasks.nuscenes_sam3.python.generator_ui.threading.Thread.start'):
                    run=restored.start({**CONFIG,'classes':rows})
                self.assertEqual((Path(run['directory'])/'classes.txt').read_text().splitlines(),
                                 [f"{row['name']} = {row['prompts']}" for row in rows])
                self.assertEqual(json.loads((Path(run['directory'])/'classes.display_names.json').read_text()),
                                 {row['name']:row['display_name'] for row in rows})
                self.assertEqual(json.loads((Path(run['directory'])/'classes.colors.json').read_text()),
                                 {row['name']:row['color'] for row in rows})
                before=saved.read_bytes()
                with self.assertRaises(ValueError):restored.save_classes({'classes':rows+[rows[0]]})
                self.assertEqual(saved.read_bytes(),before)
                self.assertFalse((root/'original.txt').exists())
                self.assertEqual(BOOT['classes'],CONFIG['classes'])

    def test_corrupt_saved_classes_report_error_and_keep_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);jobs=root/'jobs';jobs.mkdir()
            path=jobs/'semantic_classes.json';path.write_text('{broken')
            with patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):
                generator=Generator(root,root/'classes.txt',jobs)
            self.assertEqual(generator.bootstrap['classes'],CONFIG['classes'])
            self.assertIn('classes_error',generator.bootstrap)
            self.assertEqual(path.read_text(),'{broken')

    def test_display_names_are_independent_and_legacy_classes_migrate(self):
        legacy=[{key:value for key,value in row.items() if key!='display_name'} for row in CONFIG['classes']]
        normalized=validated_classes(legacy)
        self.assertEqual(normalized[0]['display_name'],'道路')
        custom=[{**CONFIG['classes'][0],'display_name':'城市道路 / Urban road'},*CONFIG['classes'][1:]]
        self.assertEqual(validated_classes(custom),custom)
        self.assertEqual(validated_classes([{**custom[0],'display_name':''}])[0]['display_name'],'道路')
        for value in (42,'bad\nlabel','x'*129):
            with self.subTest(display_name=value),self.assertRaises(ValueError):
                validated_classes([{**custom[0],'display_name':value}])

    def test_plane_parameters_and_color_validation(self):
        raw={**CONFIG,'bev_resolution':.25,'bev_roi_size':80,'max_edge':3.,'map_resolution':.5,'occupancy_resolution':.25}
        config,_=validated_config(raw,SCENES)
        command=command_for(config,Path('/data'),Path('/classes.txt'),Path('/output'))
        self.assertEqual(command[command.index('--occupancy-resolution')+1],'0.25')
        for flag,value in (('--bev-resolution','0.25'),('--bev-roi-size','80.0'),('--max-edge','3.0'),('--map-resolution','0.5')):
            self.assertEqual(command[command.index(flag)+1],value)
        self.assertNotIn('--plane-z',command);self.assertNotIn('--max-distance',command)
        for options in ({'bev_resolution':0},{'bev_roi_size':-1},{'bev_roi_size':100.1,'bev_resolution':.2},
                        {'bev_roi_size':1000,'bev_resolution':.02}):
            with self.subTest(options=options),self.assertRaises(ValueError):validated_config({**CONFIG,**options},SCENES)
        old=[{key:value for key,value in row.items() if key!='color'} for row in CONFIG['classes']]
        self.assertEqual(validated_classes(old)[0]['color'],'#d29b14')
        self.assertEqual(validated_classes([{**CONFIG['classes'][0],'color':'#ABCDEF'}])[0]['color'],'#abcdef')
        for color in ('red','#123',True,None,[1,2,3]):
            with self.subTest(color=color),self.assertRaises(ValueError):
                validated_classes([{**CONFIG['classes'][0],'color':color}])

    def test_version_selects_matching_scene_cache_and_command(self):
        trainval=[{'name':'scene-0001','frames':40,'available':True}]
        with tempfile.TemporaryDirectory() as directory,patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):
            root=Path(directory);generator=Generator(root,root/'classes.txt',root/'jobs')
            with patch('tasks.nuscenes_sam3.python.generator_ui.dataset_scenes',return_value=trainval) as discover:
                self.assertEqual(generator.scenes_for('v1.0-trainval')['scenes'],trainval)
                self.assertEqual(generator.scenes_for('v1.0-trainval')['scenes'],trainval)
                discover.assert_called_once_with(generator.dataset_dir,'v1.0-trainval')
            raw={**CONFIG,'version':'v1.0-trainval','scenes':['scene-0001']}
            preview=generator.preview(raw)
            self.assertEqual(preview['config']['version'],'v1.0-trainval')
            self.assertIn('--version v1.0-trainval',preview['command'])
            with self.assertRaises(ValueError):generator.preview({**raw,'version':'v1.0-mini'})
            with self.assertRaises(ValueError):generator.scenes_for('../bad')
            with self.assertRaises(ValueError):generator.preview({**raw,'version':'v1.0-test'})

    def test_trainval_scene_availability_without_gt_and_missing_camera(self):
        from types import SimpleNamespace
        from tasks.flat_ground.python.project_semantics import CAMERAS
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'samples/CAM_FRONT').mkdir(parents=True);(root/'samples/LIDAR_TOP').mkdir()
            (root/'samples/CAM_FRONT/ok.jpg').write_bytes(b'camera')
            (root/'samples/LIDAR_TOP/ok.bin').write_bytes(b'lidar')
            scenes={name:{'token':name,'name':name} for name in ('complete','incomplete')}
            sample={name:{'token':name,'scene_token':name} for name in scenes}
            channels={name:{cam:{'filename':('samples/CAM_FRONT/missing.jpg' if name=='incomplete' and cam=='CAM_BACK' else 'samples/CAM_FRONT/ok.jpg')} for cam in CAMERAS} for name in scenes}
            tables={'scene':scenes,'sample':sample,'sensor':{'sensor':{'channel':'LIDAR_TOP'}},
                    'calibrated_sensor':{'cal':{'sensor_token':'sensor'}},'sample_data':{name:{'sample_token':name,'is_key_frame':True,'calibrated_sensor_token':'cal','filename':'samples/LIDAR_TOP/ok.bin'} for name in scenes}}
            dataset=SimpleNamespace(root=root,tables=tables,channels=channels)
            with patch('tasks.nuscenes_sam3.python.generator_ui.CameraFrames',return_value=dataset) as loader:
                rows=dataset_scenes(root,'v1.0-trainval')
            loader.assert_called_once_with(root,version='v1.0-trainval')
            self.assertTrue(rows[0]['available']);self.assertFalse(rows[1]['available'])
            self.assertEqual(rows[0]['split'],'trainval')

    def test_temporal_defaults_disabled_and_command_omits_all_temporal_flags(self):
        config,_=validated_config(CONFIG,SCENES)
        self.assertEqual(config['temporal_relabel'],DEFAULT_TEMPORAL)
        self.assertIs(type(config['temporal_relabel']['enabled']),bool)
        for key in ('max_time_gap','depth_tolerance','depth_relative'):
            self.assertIs(type(config['temporal_relabel'][key]),float)
        for key in ('pixel_radius','min_votes'):
            self.assertIs(type(config['temporal_relabel'][key]),int)
        self.assertFalse(any(arg.startswith('--temporal-') for arg in command_for(config,Path('/data'),Path('/classes'),Path('/output'))))
        custom={**DEFAULT_TEMPORAL,'enabled':False,'max_time_gap':1.25,'pixel_radius':0}
        config,_=validated_config({**CONFIG,'temporal_relabel':custom},SCENES)
        self.assertEqual(config['temporal_relabel'],custom)
        self.assertFalse(any(arg.startswith('--temporal-') for arg in command_for(config,Path('/data'),Path('/classes'),Path('/output'))))
        self.assertNotIn('temporal_relabel',CONFIG)
        with patch('tasks.nuscenes_sam3.python.generator_ui.CameraFrames') as frames,patch('tasks.nuscenes_sam3.python.generator_ui.parse_class_file',return_value=[('road',['road'])]):
            frames.return_value.frames.return_value=[]
            frames.return_value.tables={'sample_data':{},'sample':{},'scene':{}}
            self.assertEqual(initial_config(Path('/data'),Path('/classes'))['defaults']['temporal_relabel'],DEFAULT_TEMPORAL)

    def test_temporal_enabled_command_preview_and_saved_run_configuration(self):
        temporal={'enabled':True,'max_time_gap':1,'depth_tolerance':.5,'depth_relative':0,
                  'pixel_radius':3,'min_votes':2}
        raw={**CONFIG,'temporal_relabel':temporal}
        config,_=validated_config(raw,SCENES)
        expected={**temporal,'max_time_gap':1.,'depth_relative':0.}
        self.assertEqual(config['temporal_relabel'],expected)
        command=command_for(config,Path('/data'),Path('/classes'),Path('/output'))
        self.assertEqual(command.count('--temporal-relabel'),1)
        for key in ('max_time_gap','depth_tolerance','depth_relative','pixel_radius','min_votes'):
            flag='--temporal-'+key.replace('_','-')
            self.assertEqual(command.count(flag),1)
            self.assertEqual(command[command.index(flag)+1],str(expected[key]))
        with tempfile.TemporaryDirectory() as directory,patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):
            root=Path(directory);generator=Generator(root,root/'classes.txt',root/'jobs')
            self.assertTrue(generator.bootstrap['capabilities']['temporal_relabel'])
            preview=generator.preview(raw)
            self.assertEqual(preview['config']['temporal_relabel'],expected)
            self.assertIn('--temporal-relabel',preview['command'])
            with patch('tasks.nuscenes_sam3.python.generator_ui.threading.Thread.start'):
                run=generator.start(raw)
            saved=json.loads((Path(run['directory'])/'ui_config.json').read_text())
            self.assertEqual(saved['temporal_relabel'],expected)
            self.assertEqual(generator.runs[run['id']]['config']['temporal_relabel'],expected)

    def test_temporal_invalid_values_rejected_even_when_disabled(self):
        invalid=[True,[], 'on',{'enabled':'true'},{'enabled':1},{'extra':1},
                 {'max_time_gap':0},{'max_time_gap':-1},{'max_time_gap':True},
                 {'max_time_gap':'0.75'},{'max_time_gap':float('inf')},
                 {'depth_tolerance':-.1},{'depth_tolerance':True},{'depth_tolerance':float('nan')},
                 {'depth_relative':-.01},{'depth_relative':True},{'depth_relative':float('inf')},
                 {'pixel_radius':-1},{'pixel_radius':2.5},{'pixel_radius':True},
                 {'min_votes':0},{'min_votes':1.5},{'min_votes':True},{'min_votes':65536}]
        for temporal in invalid:
            with self.subTest(temporal=temporal),self.assertRaises(ValueError):
                validated_config({**CONFIG,'temporal_relabel':temporal},SCENES)
        # Numeric zero tolerances/radius are accepted; neither numeric strings nor bools coerce.
        config,_=validated_config({**CONFIG,'temporal_relabel':{'depth_tolerance':0,'depth_relative':0,'pixel_radius':0}},SCENES)
        self.assertEqual(config['temporal_relabel'],{**DEFAULT_TEMPORAL,'depth_tolerance':0.,'depth_relative':0.,'pixel_radius':0})

    def test_optional_grid_projection_configuration_and_command(self):
        config,_=validated_config(CONFIG,SCENES)
        self.assertFalse(config['compute_grid_projection'])
        self.assertNotIn('--compute-grid-projection',command_for(config,Path('/data'),Path('/classes.txt'),Path('/output')))
        raw={**CONFIG,'compute_grid_projection':True,'grid_projection_samples':5,'grid_projection_max_distance':60.}
        config,_=validated_config(raw,SCENES)
        command=command_for(config,Path('/data'),Path('/classes.txt'),Path('/output'))
        self.assertIn('--compute-grid-projection',command)
        self.assertEqual(command[command.index('--grid-projection-samples')+1],'5')
        self.assertEqual(command[command.index('--grid-projection-max-distance')+1],'60.0')
        for options in ({'compute_grid_projection':'true'},{'grid_projection_samples':0},
                        {'grid_projection_samples':9},{'grid_projection_samples':2.5},
                        {'grid_projection_samples':True},{'grid_projection_max_distance':0},
                        {'grid_projection_max_distance':float('nan')},{'grid_projection_max_distance':True}):
            with self.subTest(options=options),self.assertRaises(ValueError):
                validated_config({**raw,**options},SCENES)

    def test_optional_elevation_fill_configuration_and_command(self):
        config,_=validated_config(CONFIG,SCENES)
        self.assertFalse(config['compute_elevation_fill'])
        self.assertEqual(config['elevation_fill_radius'],2)
        self.assertEqual(config['elevation_fill_max_distance'],80.)
        command=command_for(config,Path('/data'),Path('/classes.txt'),Path('/output'))
        for flag in ('--compute-elevation-fill','--elevation-fill-radius','--elevation-fill-max-distance'):
            self.assertNotIn(flag,command)
        raw={**CONFIG,'compute_elevation_fill':True,'elevation_fill_radius':5,'elevation_fill_max_distance':42.5}
        config,_=validated_config(raw,SCENES)
        self.assertIs(type(config['compute_elevation_fill']),bool)
        self.assertEqual(config['elevation_fill_radius'],5)
        self.assertEqual(config['elevation_fill_max_distance'],42.5)
        command=command_for(config,Path('/data'),Path('/classes.txt'),Path('/output'))
        self.assertEqual(command.count('--compute-elevation-fill'),1)
        self.assertEqual(command[command.index('--elevation-fill-radius')+1],'5')
        self.assertEqual(command[command.index('--elevation-fill-max-distance')+1],'42.5')
        for options in ({'compute_elevation_fill':'true'},{'compute_elevation_fill':1},
                        {'elevation_fill_radius':0},{'elevation_fill_radius':65},
                        {'elevation_fill_radius':1.5},{'elevation_fill_radius':True},
                        {'elevation_fill_max_distance':0},{'elevation_fill_max_distance':float('nan')},
                        {'elevation_fill_max_distance':float('inf')},{'elevation_fill_max_distance':True},
                        {'elevation_fill_max_distance':10**400}):
            with self.subTest(options=options),self.assertRaises(ValueError):
                validated_config({**raw,**options},SCENES)

    def test_http_classes_endpoint_persists_and_reloads_display_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):
                generator=Generator(root,root/'classes.txt',root/'jobs')
            server=ThreadingHTTPServer(('127.0.0.1',0),handler_class(generator))
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            def post(rows,token):
                request=urllib.request.Request(base+'/api/classes',json.dumps({'classes':rows}).encode(),
                                               headers={'Content-Type':'application/json','X-Generator-Token':token})
                return urllib.request.urlopen(request,timeout=5)
            try:
                with urllib.request.urlopen(base+'/api/config',timeout=5) as response:boot=json.load(response)
                self.assertTrue(boot['capabilities']['class_display_names'])
                rows=list(reversed(CONFIG['classes']))
                with post(rows,boot['token']) as response:self.assertEqual(json.load(response)['classes'],rows)
                with urllib.request.urlopen(base+'/api/config',timeout=5) as response:self.assertEqual(json.load(response)['classes'],rows)
                with self.assertRaises(urllib.error.HTTPError) as error:post(rows,'wrong-token')
                self.assertEqual(error.exception.code,403)
                self.assertEqual(json.loads(generator.classes_path.read_text())['classes'],rows)
            finally:server.shutdown();server.server_close();thread.join(timeout=5)

    def test_stop_terminates_only_managed_child_and_marks_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch('tasks.nuscenes_sam3.python.generator_ui.initial_config',return_value=BOOT):generator=Generator(root,root/'c.txt',root/'jobs')
            with patch('tasks.nuscenes_sam3.python.generator_ui.command_for',return_value=[sys.executable,'-u','-c','import time;print("started",flush=True);time.sleep(30)']):
                run=generator.start(CONFIG)
            deadline=time.monotonic()+5
            while generator.runs[run['id']]['status']=='starting' and time.monotonic()<deadline:time.sleep(.01)
            with self.assertRaises(ValueError):generator.start(CONFIG)
            generator.stop(run['id']);generator.runs[run['id']]['_thread'].join(timeout=10)
            self.assertEqual(generator.runs[run['id']]['status'],'stopped')


class ExportDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        for name,value in (('installed_versions',['v1.0-mini','v1.0-trainval']),('initial_config',BOOT)):
            mocked=patch('tasks.nuscenes_sam3.python.generator_ui.'+name,return_value=value)
            mocked.start();self.addCleanup(mocked.stop)
        self.generator=Generator(self.root/'dataset',self.root/'classes.txt',self.root/'jobs',self.root/'bev dataset')
        self.source_dir=self.root/'jobs/source';self.source_dir.mkdir()
        self.scene_dir=self.source_dir/'output/scenes/scene-0103';self.scene_dir.mkdir(parents=True)
        # The source taxonomy deliberately differs from the current generator classes.
        self.manifest={'scene':'scene-0103','classes':[{'id':7,'name':'custom_surface'}],
                       'frames':[{'sample_token':'one'},{'sample_token':'two'}]}
        self.write_manifest(self.manifest)
        (self.scene_dir/'occupancy_flat.json').write_text(json.dumps({'fused':{'cell_count':1}}))
        self.write_occupancy()
        self.source={'id':'source','directory':str(self.source_dir),'output_dir':str(self.source_dir/'output'),
                     'status':'completed','created_at':'2026-01-01','config':{'version':'v1.0-mini'},
                     'progress':{'current':12,'total':12,'unit':'camera_images'},'result_url':None}
        self.generator.runs['source']=self.source;self.generator.persist(self.source)
        self.raw={'source_run_id':'source','version':'v1.0-mini','scenes':['scene-0103'],
                  'bev_resolution':.2,'bev_roi_size':100.}

    def write_manifest(self,manifest):
        (self.scene_dir/'manifest.json').write_text(json.dumps(manifest))

    def write_occupancy(self,**arrays):
        if not arrays:
            arrays={'fused_indices':np.array([[0,0]],dtype=np.int64),
                    'fused_class_ids':np.array([7],dtype=np.uint8),'fused_point_counts':np.array([2],dtype=np.uint64)}
        np.savez_compressed(self.scene_dir/'occupancy_flat.npz',**arrays)

    def queued_export(self,raw=None):
        with patch('tasks.nuscenes_sam3.python.generator_ui.threading.Thread.start'):
            return self.generator.export_dataset(self.raw if raw is None else raw)

    def test_exportable_scenes_lists_actual_outputs_requested_missing_and_partial(self):
        self.source['scenes']=['scene-0103','scene-missing']
        self.write_manifest({**self.manifest,'metadata':{'dataset_scene_frames':40,'complete_scene':False}})
        complete=self.scene_dir.parent/'scene-0916';complete.mkdir()
        (complete/'manifest.json').write_text(json.dumps({**self.manifest,'scene':'scene-0916',
                                                        'metadata':{'dataset_scene_frames':2,'complete_scene':True}}))
        for name in ('occupancy_flat.json','occupancy_flat.npz'):
            (complete/name).write_bytes((self.scene_dir/name).read_bytes())
        # An actual directory with no manifest must not look exportable either.
        (self.scene_dir.parent/'scene-unfinished').mkdir()
        with patch('tasks.nuscenes_sam3.python.generator_ui.dataset_scenes',side_effect=AssertionError('No raw dataset scan')),\
                patch('tasks.nuscenes_sam3.python.generator_ui.CameraFrames',side_effect=AssertionError('No dataset metadata load')),\
                patch('numpy.load',side_effect=AssertionError('No NPZ arrays')),\
                patch('zipfile.ZipFile.open',side_effect=AssertionError('Only ZIP member names')):
            listing=self.generator.exportable_scenes('source')
        self.assertEqual(set(listing),{'source_run_id','version','scenes','output_root'})
        self.assertEqual(listing['source_run_id'],'source')
        self.assertEqual(listing['version'],'v1.0-mini')
        self.assertEqual(listing['output_root'],str(self.root/'bev dataset'))
        rows={row['name']:row for row in listing['scenes']}
        self.assertEqual(list(rows),['scene-0103','scene-0916','scene-missing','scene-unfinished'])
        self.assertEqual(rows['scene-0103'],{'name':'scene-0103','frames':2,'dataset_frames':40,
                                           'complete_scene':False,'available':True,'reason':''})
        self.assertEqual(rows['scene-0916'],{'name':'scene-0916','frames':2,'dataset_frames':2,
                                           'complete_scene':True,'available':True,'reason':''})
        for name in ('scene-missing','scene-unfinished'):
            self.assertFalse(rows[name]['available']);self.assertIn('manifest',rows[name]['reason'])
            self.assertEqual(rows[name]['frames'],0)
        # Broken outputs that are not selected never block a valid partial export.
        run=self.queued_export()
        self.assertEqual(run['scenes'],['scene-0103']);self.assertEqual(run['estimated_frames'],2)

    def test_exportable_scenes_reports_invalid_metadata_and_missing_occupancy(self):
        for metadata in ([],None,{'dataset_scene_frames':'40'},{'dataset_scene_frames':True},
                         {'dataset_scene_frames':1},{'complete_scene':'false'}):
            self.write_manifest({**self.manifest,'metadata':metadata})
            with self.subTest(metadata=metadata):
                row=self.generator.exportable_scenes('source')['scenes'][0]
                self.assertFalse(row['available']);self.assertIn('metadata',row['reason'])
                with self.assertRaisesRegex(ValueError,'metadata'):self.generator.export_dataset(self.raw)
        self.write_manifest(self.manifest)
        flat_path=self.scene_dir/'occupancy_flat.json';original=flat_path.read_text()
        for content in ('{broken','[]','null'):
            flat_path.write_text(content)
            with self.subTest(occupancy_metadata=content):
                row=self.generator.exportable_scenes('source')['scenes'][0]
                self.assertFalse(row['available']);self.assertIn('metadata',row['reason'])
                with self.assertRaisesRegex(ValueError,'metadata'):self.generator.export_dataset(self.raw)
        flat_path.write_text(original)
        npz_path=self.scene_dir/'occupancy_flat.npz';npz_path.unlink()
        row=self.generator.exportable_scenes('source')['scenes'][0]
        self.assertFalse(row['available']);self.assertIn('occupancy file',row['reason'])
        self.assertEqual(row['frames'],2)
        self.write_occupancy(frame_0_indices=np.array([[0,0]]))
        row=self.generator.exportable_scenes('source')['scenes'][0]
        self.assertFalse(row['available']);self.assertIn('fused',row['reason'])
        npz_path.write_bytes(b'not an archive')
        row=self.generator.exportable_scenes('source')['scenes'][0]
        self.assertFalse(row['available']);self.assertIn('archive',row['reason'])
        self.assertEqual(set(self.generator.runs),{'source'})
        self.assertFalse((self.root/'bev dataset').exists())

    def test_exportable_scenes_manifest_matching_and_export_revalidation(self):
        for manifest in ({**self.manifest,'scene':'scene-other'},{**self.manifest,'frames':[]},[],None):
            self.write_manifest(manifest)
            with self.subTest(manifest=manifest):
                row=self.generator.exportable_scenes('source')['scenes'][0]
                self.assertFalse(row['available']);self.assertTrue(row['reason'])
        (self.scene_dir/'manifest.json').write_text('{broken')
        self.assertFalse(self.generator.exportable_scenes('source')['scenes'][0]['available'])
        self.write_manifest(self.manifest)
        self.assertTrue(self.generator.exportable_scenes('source')['scenes'][0]['available'])
        (self.scene_dir/'occupancy_flat.npz').unlink()
        with self.assertRaisesRegex(ValueError,'occupancy file'):self.generator.export_dataset(self.raw)

    def test_exportable_scenes_source_identity_version_and_legacy_metadata(self):
        row=self.generator.exportable_scenes('source')['scenes'][0]
        self.assertIsNone(row['dataset_frames']);self.assertIsNone(row['complete_scene'])
        self.write_manifest({**self.manifest,'metadata':{'dataset_scene_frames':2}})
        self.assertTrue(self.generator.exportable_scenes('source')['scenes'][0]['complete_scene'])
        self.source['version']='v1.0-trainval'
        self.assertEqual(self.generator.exportable_scenes('source')['version'],'v1.0-mini')
        self.source['config']={}
        self.assertEqual(self.generator.exportable_scenes('source')['version'],'v1.0-trainval')
        del self.source['version']
        self.assertEqual(self.generator.exportable_scenes('source')['version'],'v1.0-mini')
        for identifier in ('missing',None,[]):
            with self.subTest(identifier=identifier),self.assertRaisesRegex(ValueError,'Unknown source'):
                self.generator.exportable_scenes(identifier)
        for status in ('starting','running','stopping','failed','stopped','interrupted'):
            self.source['status']=status
            with self.subTest(status=status),self.assertRaisesRegex(ValueError,'completed generation'):
                self.generator.exportable_scenes('source')
        self.source['status']='completed';self.source['kind']='bev_dataset'
        with self.assertRaisesRegex(ValueError,'completed generation'):self.generator.exportable_scenes('source')
        self.source['kind']='generation';self.source['config']=[]
        with self.assertRaisesRegex(ValueError,'configuration'):self.generator.exportable_scenes('source')

    def test_http_exportable_scenes_route_no_token_and_clear_source_errors(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler_class(self.generator))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            for token in (None,'wrong-token'):
                headers={} if token is None else {'X-Generator-Token':token}
                request=urllib.request.Request(base+'/api/runs/source/bev-scenes',headers=headers)
                with urllib.request.urlopen(request,timeout=5) as response:
                    listing=json.load(response);self.assertEqual(response.status,200)
                self.assertEqual(listing['source_run_id'],'source');self.assertTrue(listing['scenes'][0]['available'])
            with urllib.request.urlopen(base+'/api/runs/source',timeout=5) as response:
                self.assertEqual(json.load(response)['id'],'source')
            for identifier,status in (('missing','completed'),('source','failed')):
                self.source['status']=status
                with self.subTest(identifier=identifier),self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(base+f'/api/runs/{identifier}/bev-scenes',timeout=5)
                self.assertEqual(error.exception.code,400)
                self.assertIn('source',json.load(error.exception)['error'].lower())
        finally:server.shutdown();server.server_close();thread.join(timeout=5)

    def test_export_command_metadata_and_restart(self):
        with patch('tasks.nuscenes_sam3.python.generator_ui.dataset_scenes',side_effect=AssertionError('No heavy scan')):
            run=self.queued_export({**self.raw,'classes':[]})
        command=shlex.split(run['command'])
        self.assertEqual(command[:4],[sys.executable,'-u','-m','tasks.nuscenes_sam3.python.bev_dataset'])
        for flag,value in (('--input-dir',str(self.source_dir/'output/scenes')),('--output-dir',str(self.root/'bev dataset'/run['id'])),
                           ('--dataset-dir',str(self.root/'dataset')),('--version','v1.0-mini'),
                           ('--scenes','scene-0103'),('--resolution','0.2'),('--roi-size','100.0')):
            self.assertEqual(command[command.index(flag)+1],value)
        self.assertNotIn('--classes-file',command)
        self.assertEqual(run['kind'],'bev_dataset');self.assertEqual(run['source_run_id'],'source')
        self.assertEqual(run['progress'],{'current':0,'total':2,'unit':'frames'})
        self.assertEqual(run['config'],{'version':'v1.0-mini','scenes':['scene-0103'],
                                      'bev_resolution':.2,'bev_roi_size':100.,'label_source':'occupancy_flat_fused'})
        self.assertIsNone(run['result_url'])
        self.assertEqual(Path(run['directory']).parent,self.root/'jobs')
        self.assertFalse((Path(run['directory'])/'classes.txt').exists())
        self.assertEqual(json.loads((Path(run['directory'])/'job.json').read_text())['config'],run['config'])
        restored=Generator(self.root/'dataset',self.root/'classes.txt',self.root/'jobs',self.root/'bev dataset')
        self.assertEqual(restored.runs[run['id']]['status'],'interrupted')
        self.assertEqual(restored.runs[run['id']]['kind'],'bev_dataset')
        self.assertEqual(restored.runs[run['id']]['output_dir'],run['output_dir'])
        self.assertEqual(restored.runs['source']['status'],'completed')

    def test_source_and_request_validation_has_no_job_side_effects(self):
        invalid=[None,[],{}, {**self.raw,'source_run_id':'missing'},{**self.raw,'source_run_id':[]},
                 {**self.raw,'version':'v1.0-trainval'},{**self.raw,'version':'v1.0-test'},
                 {**self.raw,'scenes':[]},{**self.raw,'scenes':['scene-0103','scene-0103']},
                 {**self.raw,'scenes':['scene-missing']},{**self.raw,'scenes':['../scene-0103']},
                 {**self.raw,'scenes':['scene-0103/../../outside']},{**self.raw,'scenes':[{}]}]
        for key in ('bev_resolution','bev_roi_size'):
            invalid.extend({**self.raw,key:value} for value in (0,-1,True,None,'0.2',float('nan'),float('inf'),10**400))
        invalid.extend(({**self.raw,'bev_roi_size':100.1},{**self.raw,'bev_resolution':.01,'bev_roi_size':1000},
                        {**self.raw,'bev_roi_size':.01,'bev_resolution':100}))
        for raw in invalid:
            with self.subTest(raw=raw),self.assertRaises(ValueError):self.generator.export_dataset(raw)
        for status in ('failed','stopped','interrupted'):
            self.source['status']=status
            with self.subTest(status=status),self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        self.source['status']='completed';self.source['kind']='bev_dataset'
        with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        self.assertEqual(set(self.generator.runs),{'source'})
        self.assertEqual(list((self.root/'jobs').iterdir()),[self.source_dir])
        self.assertFalse((self.root/'bev dataset').exists())

    def test_selected_manifest_must_be_complete_and_occupancy_fused(self):
        for manifest in ({**self.manifest,'scene':'scene-other'},{**self.manifest,'frames':[]},
                         {**self.manifest,'frames':{}},[],None):
            self.write_manifest(manifest)
            with self.subTest(manifest=manifest),self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        (self.scene_dir/'manifest.json').write_text('{broken')
        with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        self.write_manifest(self.manifest)
        for filename in ('manifest.json','occupancy_flat.json','occupancy_flat.npz'):
            path=self.scene_dir/filename;content=path.read_bytes();path.unlink()
            try:
                with self.subTest(missing=filename),self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
            finally:path.write_bytes(content)
        self.write_occupancy(frame_0_indices=np.array([[0,0]]))
        with self.assertRaisesRegex(ValueError,'fused'):self.generator.export_dataset(self.raw)
        (self.scene_dir/'occupancy_flat.npz').write_bytes(b'not an archive')
        with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        self.assertEqual(set(self.generator.runs),{'source'})

    def test_export_and_generation_share_active_job_exclusion(self):
        for status in ('starting','running','stopping'):
            self.generator.runs['active']={'id':'active','status':status}
            with self.subTest(status=status):
                with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
                with self.assertRaises(ValueError):self.generator.start(CONFIG)
        del self.generator.runs['active']
        run=self.queued_export()
        with self.assertRaises(ValueError):self.generator.start(CONFIG)
        with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        self.generator.runs[run['id']]['status']='failed'
        self.source['kind']='generation'
        run=self.queued_export({key:value for key,value in self.raw.items() if key not in ('version','bev_resolution','bev_roi_size')})
        self.assertEqual(run['config']['bev_resolution'],.2)
        self.assertEqual(run['config']['bev_roi_size'],100.)

    def test_worker_export_progress_failure_and_success_without_viewer_link(self):
        original_popen=subprocess.Popen
        def launch(script):
            def child(command,**kwargs):
                output=command[command.index('--output-dir')+1]
                return original_popen([sys.executable,'-u','-c',script,output],**kwargs)
            with patch('tasks.nuscenes_sam3.python.generator_ui.subprocess.Popen',side_effect=child):
                run=self.generator.export_dataset(self.raw)
                self.generator.runs[run['id']]['_thread'].join(timeout=10)
            self.assertFalse(self.generator.runs[run['id']]['_thread'].is_alive())
            return self.generator.snapshot(self.generator.runs[run['id']])
        failed=launch("import sys;print('CAM_FRONT: configured instances=1');print('BEV_DATASET_FRAMEWORK ignored');print('BEV_DATASET_FRAME one',flush=True);sys.exit(3)")
        self.assertEqual(failed['status'],'failed');self.assertEqual(failed['exit_code'],3)
        self.assertEqual(failed['progress'],{'current':1,'total':2,'unit':'frames'})
        script="from pathlib import Path;import sys;d=Path(sys.argv[1]);(d/'scenes').mkdir(parents=True);(d/'report.json').write_text('{}');(d/'scenes/index.html').write_text('no viewer link');print('BEV_DATASET_FRAME one');print('BEV_DATASET_FRAME two',flush=True)"
        completed=launch(script)
        self.assertEqual(completed['status'],'completed');self.assertEqual(completed['exit_code'],0)
        self.assertEqual(completed['progress'],{'current':2,'total':2,'unit':'frames'})
        self.assertIsNone(completed['result_url'])
        self.assertTrue((Path(completed['output_dir'])/'report.json').is_file())
        self.assertIn('BEV_DATASET_FRAME two',completed['log_tail'])
        restored=Generator(self.root/'dataset',self.root/'classes.txt',self.root/'jobs',self.root/'bev dataset')
        self.assertEqual(restored.runs[completed['id']]['status'],'completed')
        self.assertEqual(restored.runs[completed['id']]['source_run_id'],'source')
        self.assertIsNone(restored.runs[completed['id']]['result_url'])

    def test_legacy_source_version_falls_back_to_root_metadata(self):
        self.source['config']={};self.source['version']='v1.0-trainval'
        with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        raw={key:value for key,value in self.raw.items() if key!='version'}
        run=self.queued_export(raw)
        self.assertEqual(run['config']['version'],'v1.0-trainval')
        command=shlex.split(run['command'])
        self.assertEqual(command[command.index('--version')+1],'v1.0-trainval')

    def test_default_dataset_root_and_selected_scene_frame_total(self):
        with patch('tasks.nuscenes_sam3.python.generator_ui.ROOT',self.root):
            generator=Generator(self.root/'dataset',self.root/'classes.txt',self.root/'other jobs')
        self.assertEqual(generator.bev_dataset_root,self.root/'output/bev_dataset')
        self.assertEqual(generator.bootstrap['bev_dataset_root'],str(self.root/'output/bev_dataset'))
        second=self.scene_dir.parent/'scene-0916';second.mkdir()
        (second/'manifest.json').write_text(json.dumps({**self.manifest,'scene':'scene-0916','frames':[{'sample_token':'three'}]}))
        for name in ('occupancy_flat.json','occupancy_flat.npz'):
            (second/name).write_bytes((self.scene_dir/name).read_bytes())
        run=self.queued_export({**self.raw,'scenes':['scene-0916','scene-0103']})
        self.assertEqual(run['scenes'],['scene-0103','scene-0916'])
        self.assertEqual(run['progress']['total'],3)

    def test_source_occupancy_paths_and_symlinks_cannot_escape_scene(self):
        outside=self.root/'outside.json';outside.write_text('{}')
        self.write_manifest({**self.manifest,'occupancy_flat':{'metadata_file':str(outside)}})
        with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)
        self.write_manifest(self.manifest)
        path=self.scene_dir/'occupancy_flat.json';path.unlink();path.symlink_to(outside)
        with self.assertRaises(ValueError):self.generator.export_dataset(self.raw)

    def test_safe_serving_does_not_follow_dataset_media_outside_output(self):
        run=self.queued_export();output=Path(run['output_dir']);output.mkdir(parents=True)
        outside=self.root/'raw.jpg';outside.write_bytes(b'private dataset media')
        (output/'media.jpg').symlink_to(outside)
        with self.assertRaises(FileNotFoundError):self.generator.result_path(run['id'],'media.jpg')
        with self.assertRaises(FileNotFoundError):self.generator.result_path(run['id'],'../raw.jpg')

    def test_http_export_endpoint_token_validation_and_bootstrap(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler_class(self.generator))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        def post(raw,token):
            request=urllib.request.Request(base+'/api/export-bev-dataset',json.dumps(raw).encode(),
                                           headers={'Content-Type':'application/json','X-Generator-Token':token})
            return urllib.request.urlopen(request,timeout=5)
        try:
            with urllib.request.urlopen(base+'/api/config',timeout=5) as response:boot=json.load(response)
            self.assertEqual(boot['bev_dataset_root'],str(self.root/'bev dataset'))
            self.assertTrue(boot['capabilities']['bev_dataset_export'])
            with self.assertRaises(urllib.error.HTTPError) as error:post(self.raw,'wrong-token')
            self.assertEqual(error.exception.code,403)
            with self.assertRaises(urllib.error.HTTPError) as error:post({**self.raw,'scenes':[]},boot['token'])
            self.assertEqual(error.exception.code,400)
            with patch.object(self.generator,'_worker'):
                with post(self.raw,boot['token']) as response:
                    self.assertEqual(response.status,201);run=json.load(response)
            self.generator.runs[run['id']]['_thread'].join(timeout=5)
            self.assertEqual(run['kind'],'bev_dataset');self.assertEqual(run['source_run_id'],'source')
            self.assertIsNone(run['result_url'])
        finally:server.shutdown();server.server_close();thread.join(timeout=5)


if __name__=='__main__':unittest.main()
