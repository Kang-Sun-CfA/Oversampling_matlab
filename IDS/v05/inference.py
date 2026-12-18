import numpy as np
import pandas as pd
import logging
import torch
from torch.utils.data import DataLoader

try:
    from IDS.v05.model import build_model
    from IDS.v05.trainer import run_model
except ImportError:
    logging.warning('assuming modules are here')
    from model import build_model
    from trainer import run_model


def r2_score(predict,target):
    '''
    coefficient of determination over pixels where both are finite
    predict,target:
        arrays of the same shape, e.g., [nframe,1,H,W]
    '''
    mask = np.isfinite(predict) & np.isfinite(target)
    residual = np.sum(np.square(target[mask]-predict[mask]))
    total = np.sum(np.square(target[mask]-target[mask].mean()))
    return 1-residual/total


def frame_point_rate(model,frame_df,device=None):
    '''
    learned point-source rates at the raw time of each frame
    frame_df:
        e.g., CropDataset.frame_df, with columns t and local_hour
    returns:
        [nframe,nsource], mol s-1
    '''
    device = device or next(model.parameters()).device
    time = torch.tensor(frame_df[['t','local_hour']].to_numpy(),dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model.get_point_rate(time.to(device)).cpu().numpy()


def cems_frame_rate(cems,pss_df,frame_df,rolling_window=None):
    '''
    CEMS rates matched to frames, computed once as they do not change in training.
    CEMS rates are hourly by local_dt, the beginning of the operating hour, so a 
    frame at local hour 13.5 takes CEMS hour 13 (13:00-14:00), averaged over 
    the frame's interval
    rolling_window:
        optional smoothing within each hour's series, e.g., '30d' as v04
    returns:
        [nframe,nsource] mol s-1, nan where CEMS has no data
    '''
    hours = np.floor(frame_df['local_hour'].to_numpy()).astype(int)
    rate = np.full((len(frame_df),len(pss_df)),np.nan)
    fids_with_data = set(cems.fedf.index.get_level_values(0))
    for isource,fid in enumerate(pss_df.index):
        if fid not in fids_with_data:
            continue
        series = cems.fedf.loc[fid]['NOx (mol/s)']
        for hour in np.unique(hours):
            # one series per operating hour, so smoothing never mixes hours
            hourly = series[series.index.hour == hour]
            if rolling_window:
                hourly = hourly.rolling(rolling_window,center=True).mean()
            for iframe in np.where(hours == hour)[0]:
                start,end = frame_df['start'].iloc[iframe],frame_df['end'].iloc[iframe]
                in_frame = (hourly.index >= start) & (hourly.index < end)
                rate[iframe,isource] = hourly[in_frame].mean()
    return rate


def compare_cems(point_rate,cems_rate,frame_df,pss_df):
    '''
    learned point-source rates vs CEMS. the basic unit is a facility at a local 
    hour, e.g., 2167_lh13; tropomi has one unit per facility, tempo several
    point_rate,cems_rate:
        [nframe,nsource], learned rates at frame times and cems_frame_rate
    returns:
        pser_df: one row per (frame, source), with unit, learned, and cems
        cor: pd.Series of correlations over frames per unit, and 'all' over all 
            rows, which also reflects size differences between sources
    '''
    nframe,nsource = point_rate.shape
    hours = np.floor(frame_df['local_hour'].to_numpy()).astype(int)
    fids = np.tile(pss_df.index.to_numpy(),nframe)
    pser_df = pd.DataFrame({
        'fid':fids,
        'local_hour':np.repeat(frame_df['local_hour'].to_numpy(),nsource),
        'start':np.repeat(frame_df['start'].to_numpy(),nsource),
        'end':np.repeat(frame_df['end'].to_numpy(),nsource),
        'learned':point_rate.ravel(),
        'cems':cems_rate.ravel()
    })
    pser_df['unit'] = [f'{fid}_lh{hour}' for fid,hour in zip(fids,np.repeat(hours,nsource))]
    cor = pd.Series({
        unit:df['learned'].corr(df['cems']) for unit,df in pser_df.groupby('unit')
    })
    cor['all'] = pser_df['learned'].corr(pser_df['cems'])
    return pser_df,cor


class Inferencer:
    '''
    run trained models over a CropDataset, typically of the infer role (fixed 
    crops, min_valid_pixels=0), and mosaic the crops back into full frames. 
    overlapping crops are averaged after trimming `trim` pixels off crop edges 
    that are not frame edges, where the unet sees less context
    '''
    def __init__(self,models,device=None):
        '''models: a model or a list of models, e.g., from folds or seeds'''
        self.logger = logging.getLogger(__name__)
        if not isinstance(models,(list,tuple)):
            models = [models]
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.models = [model.to(self.device).eval() for model in models]
    
    @classmethod
    def from_checkpoints(cls,config,paths,device=None,pss_x=None,pss_y=None):
        '''
        models built from config, with weights from checkpoint files. pss_x/pss_y 
        are needed with point sources, the same as in training, see data.pss_xy
        '''
        models = []
        for path in paths:
            model = build_model(config,pss_x=pss_x,pss_y=pss_y)
            checkpoint = torch.load(path,map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            models.append(model)
        return cls(models,device=device)
    
    @staticmethod
    def trim_window(i,j,crop_y,crop_x,frame_y,frame_x,trim):
        '''rows and columns of a crop at (i,j) kept after trimming, as slices'''
        top = 0 if i == 0 else trim
        bottom = 0 if i+crop_y == frame_y else trim
        left = 0 if j == 0 else trim
        right = 0 if j+crop_x == frame_x else trim
        return slice(top,crop_y-bottom),slice(left,crop_x-right)
    
    def infer(self,ds,xnames,trim=2,batch_size=256):
        '''
        mosaicked frames of ds for every model
        returns dict of:
            predict: [nmodel,nframe,1,H,W], modeled DD (all_flux), loss units
            unet_out: [nmodel,nframe,C,H,W], coefficients of each predictor
            predictor: [nframe,C,H,W], the predictors, the same for all models
            target: [nframe,1,H,W], observed DD in loss units, nan where invalid
            valid_mask: [nframe,H,W]
            point_flux: [nmodel,nframe,1,H,W] and point_rate: [nmodel,nframe,nsource],
                if the models have point sources
            frame_df,xgrid,ygrid: time and space of the frames
        '''
        sampler = ds.sampler
        crop_y,crop_x = sampler.crop_y,sampler.crop_x
        frame_y,frame_x = sampler.frame_y,sampler.frame_x
        # trimmed crops must still overlap, or pixels between them are never seen
        if sampler.stride_y > crop_y-2*trim or sampler.stride_x > crop_x-2*trim:
            raise ValueError(
                f'stride ({sampler.stride_y},{sampler.stride_x}) must not exceed '
                f'crop - 2*trim ({crop_y-2*trim},{crop_x-2*trim}), or the mosaic has holes')
        nmodel,nframe = len(self.models),ds.nframe
        nchannel = sum(ds[0][xn].shape[0] for xn in xnames)
        do_point = all(getattr(model,'do_point',False) for model in self.models)
        # sums of overlapping crops, divided by counts at the end
        sums = dict(
            predict=np.zeros((nmodel,nframe,1,frame_y,frame_x),dtype=np.float32),
            unet_out=np.zeros((nmodel,nframe,nchannel,frame_y,frame_x),dtype=np.float32)
        )
        if do_point:
            sums['point_flux'] = np.zeros((nmodel,nframe,1,frame_y,frame_x),dtype=np.float32)
            point_rate = np.zeros(
                (nmodel,nframe,self.models[0].point_mlp.n_sources),dtype=np.float32)
        predictor = np.zeros((nframe,nchannel,frame_y,frame_x),dtype=np.float32)
        count = np.zeros((nframe,1,frame_y,frame_x),dtype=np.float32)
        
        loader = DataLoader(ds,batch_size=batch_size,shuffle=False)
        for imodel,model in enumerate(self.models):
            with torch.no_grad():
                for batch in loader:
                    batch = {
                        k:v.to(self.device,non_blocking=(self.device.type=='cuda'))
                        for k,v in batch.items()
                    }
                    out,predictors = run_model(model,batch,xnames)
                    fields = dict(predict=out['all_flux'],unet_out=out['unet_out'])
                    if do_point:
                        fields['point_flux'] = out['point_flux']
                    fields = {k:v.cpu().numpy() for k,v in fields.items()}
                    if imodel == 0:
                        predictors = predictors.cpu().numpy()
                    # each sample knows where its crop is, so batches can be any size
                    for b,(iframe,i,j) in enumerate(batch['crop'].tolist()):
                        ys,xs = self.trim_window(i,j,crop_y,crop_x,frame_y,frame_x,trim)
                        fy,fx = slice(i+ys.start,i+ys.stop),slice(j+xs.start,j+xs.stop)
                        for name,value in fields.items():
                            sums[name][imodel,iframe,:,fy,fx] += value[b][:,ys,xs]
                        if do_point:
                            # rates depend on time only, the same for all crops of a frame
                            point_rate[imodel,iframe] = out['point_rate'][b].cpu().numpy()
                        if imodel == 0:
                            predictor[iframe,:,fy,fx] += predictors[b][:,ys,xs]
                            count[iframe,:,fy,fx] += 1
        
        # average overlapping crops; nan where a frame has no crop (skipped crops)
        with np.errstate(invalid='ignore',divide='ignore'):
            result = {name:value/count[None] for name,value in sums.items()}
            result['predictor'] = predictor/count
        if do_point:
            result['point_rate'] = point_rate
        # observations from the dataset frames, in loss units
        dd = ds.frames[:,ds.channel_idx[ds.var_names[0]]]*ds.var_scales[0]
        result['target'] = np.where(ds.valid_mask,dd,np.nan)[:,None].astype(np.float32)
        result['valid_mask'] = ds.valid_mask
        result.update(frame_df=ds.frame_df,xgrid=ds.xgrid,ygrid=ds.ygrid)
        return result


# physical units of fields, as in the l3 files; fields not listed get no units
PHYSICAL_UNITS = {
    'column_amount_DD':'mol m-2 s-1',
    'column_amount':'mol m-2',
    'surface_altitude_DD':'mol m-1 s-1',# omega u0 dot grad(z0)
    'terrain_height_DD':'mol m-1 s-1',
    'cdl':'1', # area fractions
}

def get_channel_info(config,stream_cfg):
    '''
    name, scale, units and psf flag of each unet/predictor channel, following 
    model.xnames; cdl expands to name_codes, cafo channels (if enabled), and 
    the remaining class 'other', in the order build_cdl gives them
    returns:
        pd.DataFrame, one row per channel
    '''
    var_scales = dict(zip(stream_cfg.var_names,stream_cfg.var_scales))
    rows = []
    for xname in config.model.xnames:
        if xname == 'cdl':
            cc = config.data.cdl
            names = [name for name,codes in cc.name_codes]
            cafo_names = []
            if cc.cafo.enabled:
                paths = cc.cafo.paths
                cafo_names = list(paths.keys()) if isinstance(paths,dict) else \
                [f'cafo{i}' for i in range(len(paths))]
            names = names+[f'cafo_{name}' for name in cafo_names]+['other']
            scales = np.ones(len(names))*np.asarray(cc.get('channel_scales',1.))
            ngroup = len(cc.name_codes)
            scales[ngroup:ngroup+len(cafo_names)] *= cc.cafo.scaling
            for name,scale in zip(names,scales):
                rows.append(dict(name=name,source='cdl',scale=scale,
                                 units=PHYSICAL_UNITS['cdl']))
        elif xname == 'gia':
            rows.append(dict(name='gia',source='gia',scale=stream_cfg.var_scales[0],
                             units='m-2'))
        else:
            if xname not in var_scales:
                raise ValueError(f'{xname} is neither cdl, gia, nor in var_names!')
            rows.append(dict(name=xname,source=xname,scale=var_scales[xname],
                             units=PHYSICAL_UNITS.get(xname)))
    channel_df = pd.DataFrame(rows)
    # chemistry/topography channels skip the psf
    skip = config.model.psf.unet_skip_channels if config.model.psf.enabled else []
    channel_df['psf_applied'] = [int(i not in skip) for i in range(len(channel_df))]
    return channel_df
 

def _attr_value(value):
    '''a value netCDF attributes accept: numbers, number lists, or strings'''
    if value is None:
        return 'None'
    if isinstance(value,bool):
        return int(value)
    if isinstance(value,(int,float,np.number,str)):
        return value
    if isinstance(value,(list,tuple)) and all(
        isinstance(v,(int,float,np.number)) and not isinstance(v,bool) for v in value):
        return list(value)
    return str(value)

 
def save_infer_nc(
    infer_out,config,path,ds_name=None,
    fields=('predict','target','predictor','component'),
    physical=True,mean_models=False,pss_df=None,extra_attrs=None,dump_config=False
):
    '''
    save Inferencer.infer results as netCDF, with dimensions and attributes 
    described from config
    infer_out:
        output of Inferencer.infer; 'component' is computed if asked and missing
    config:
        the Config of the models
    ds_name:
        name of the infer dataset in config.data.datasets, which gives its stream;
        None works if config has one enabled infer dataset
    fields:
        any of predict, target, valid_mask, unet_out, predictor, component, 
        point_flux, point_rate
    physical:
        True divides out var_scales/cdl scales, so values are in physical units 
        with the l3 sign convention; False stores model units (physical x scale)
    mean_models:
        average over models (folds, seeds) and drop the model dimension
    pss_df:
        point-source table of build_point_sources, for source ids and locations
    extra_attrs:
        more global attributes, e.g., {'checkpoints':'...','contact':'...'}
    dump_config:
        whether to save all config dict in global attr
    '''
    from netCDF4 import Dataset as Ds_nc
    import yaml
    
    # dataset and stream of these results
    infer_dcs = [d for d in config.data.datasets
                 if d.role == 'infer' and d.get('enabled',True)]
    if ds_name is None:
        if len(infer_dcs) != 1:
            raise ValueError(
                f'give ds_name, one of {[d.name for d in infer_dcs]}')
        dc = infer_dcs[0]
    else:
        dc = [d for d in config.data.datasets if d.name == ds_name][0]
    sc = config.get_stream(dc.stream)
    dd_scale = sc.var_scales[0]
    dd_units = PHYSICAL_UNITS.get(sc.var_names[0])
    
    # channels, checked against the results
    channel_df = get_channel_info(config,sc)
    nchannel = infer_out['unet_out'].shape[2]
    if len(channel_df) != nchannel:
        raise ValueError(
            f'config gives {len(channel_df)} channels {list(channel_df["name"])}, '
            f'but the results have {nchannel}; is this the config of the models?')
    
    # the requested fields, with the singleton channel axis squeezed
    out = dict(infer_out)
    if 'component' in fields and 'component' not in out:
        out['component'] = out['predictor'][None]*out['unet_out']
    missing = [f for f in fields if f not in out]
    if missing:
        raise KeyError(f'{missing} not in results; available: {sorted(out)}')
    field_dims = {
        'predict':('model','frame','lat','lon'),
        'point_flux':('model','frame','lat','lon'),
        'target':('frame','lat','lon'),
        'valid_mask':('frame','lat','lon'),
        'unet_out':('model','frame','channel','lat','lon'),
        'component':('model','frame','channel','lat','lon'),
        'predictor':('frame','channel','lat','lon'),
        'point_rate':('model','frame','source'),
    }
    arrays = {}
    for field in fields:
        value = np.asarray(out[field])
        if field in ['predict','point_flux']:
            value = value[:,:,0]
        elif field == 'target':
            value = value[:,0]
        arrays[field] = value
    
    # physical units: DD fields divide by the DD scale; channel fields by theirs
    if physical:
        scales = channel_df['scale'].to_numpy()[:,None,None]
        for field in ['predict','point_flux','target','component']:
            if field in arrays:
                arrays[field] = arrays[field]/dd_scale
        if 'predictor' in arrays:
            arrays['predictor'] = arrays['predictor']/scales
        if 'unet_out' in arrays:
            # contribution = coefficient x predictor holds in both unit systems
            arrays['unet_out'] = arrays['unet_out']*scales/dd_scale
    
    if mean_models:
        for field,dims in field_dims.items():
            if field in arrays and dims[0] == 'model':
                arrays[field] = np.nanmean(arrays[field],axis=0)
        field_dims = {f:d[1:] if d[0] == 'model' else d for f,d in field_dims.items()}
    
    # frames -> (time, local_hour) when every interval has every local hour
    frame_df = out['frame_df'].reset_index(drop=True)
    local_hours = np.unique(frame_df['local_hour'])
    nlh = len(local_hours)
    split_hours = len(frame_df) % nlh == 0 and np.array_equal(
        frame_df['local_hour'].to_numpy().reshape(-1,nlh),
        np.tile(local_hours,(len(frame_df)//nlh,1)))
    if split_hours:
        time_df = frame_df.iloc[::nlh].reset_index(drop=True)
        for field in arrays:
            dims = field_dims[field]
            iframe = dims.index('frame')
            shape = arrays[field].shape
            arrays[field] = arrays[field].reshape(
                shape[:iframe]+(len(time_df),nlh)+shape[iframe+1:])
        field_dims = {f:tuple(x for dim in d for x in (
            ('time','local_hour') if dim == 'frame' else (dim,))) for f,d in field_dims.items()}
        time_dim = 'time'
    else: # e.g., frames of several specs mixed: keep one frame dimension
        time_df = frame_df
        time_dim = 'frame'
    
    # descriptions of the fields
    scaled = lambda units,scale: units if (physical or units is None) else f'{scale:g} x {units}'
    field_attrs = {
        'predict':dict(
            long_name=f'modeled {sc.var_names[0]}',units=scaled(dd_units,dd_scale),
            description='psf(sum of components with psf_applied=1 + point_flux) '
            '+ sum of components with psf_applied=0'),
        'target':dict(
            long_name=f'observed {sc.var_names[0]}',units=scaled(dd_units,dd_scale),
            description='l3 data aggregated over each time interval and local hour; '
            'nan where valid_mask is 0'),
        'valid_mask':dict(
            long_name='valid observation',
            description=f'num_samples > {sc.min_num_samples} and total_sample_weight > 0'),
        'point_flux':dict(
            long_name='point-source flux',units=scaled(dd_units,dd_scale),
            description='point-source rates placed at their pixels, before the psf'),
        'point_rate':dict(long_name='point-source emission rate',units='mol s-1'),
        'unet_out':dict(
            long_name='coefficient of each predictor channel',
            description='component = unet_out x predictor; emission factors for '
            'land types, rates for chemistry/topography terms; units per channel '
            'in coefficient_units'),
        'predictor':dict(
            long_name='predictor channels',
            description='model inputs; units per channel in channel_units'),
        'component':dict(
            long_name=f'contribution of each channel to {sc.var_names[0]}',
            units=scaled(dd_units,dd_scale),
            description='unet_out x predictor, before the psf for channels with psf_applied=1'),
    }
    
    with Ds_nc(path,'w') as nc:
        # dimensions and coordinates
        nc.createDimension('lat',len(out['ygrid']))
        nc.createDimension('lon',len(out['xgrid']))
        lat = nc.createVariable('lat','f8',('lat',))
        lat[:] = out['ygrid']
        lat.setncatts(dict(units='degrees_north',long_name='latitude of pixel centers'))
        lon = nc.createVariable('lon','f8',('lon',))
        lon[:] = out['xgrid']
        lon.setncatts(dict(units='degrees_east',long_name='longitude of pixel centers'))
        
        nc.createDimension(time_dim,len(time_df))
        nc.createDimension('nv',2)
        time_units = f'days since {config.data.base_year}-01-01 00:00:00'
        to_days = lambda col: (
            (pd.DatetimeIndex(time_df[col])-pd.Timestamp(config.data.base_year,1,1))
            /pd.Timedelta('1D')).to_numpy()
        time = nc.createVariable('time','f8',(time_dim,))
        time[:] = to_days('mid')
        time.setncatts(dict(units=time_units,calendar='standard',bounds='time_bnds',
                            long_name='middle of the aggregation interval, local time'))
        time_bnds = nc.createVariable('time_bnds','f8',(time_dim,'nv'))
        time_bnds[:] = np.stack([to_days('start'),to_days('end')],axis=1)
        time_bnds.setncatts(dict(units=time_units,long_name='interval start, end (exclusive)'))
        ispec = nc.createVariable('ispec','i4',(time_dim,))
        ispec[:] = time_df['ispec'].to_numpy()
        ispec.long_name = 'index of (interval, offset) in the specs attribute'
        if 'icdl' in time_df and config.data.cdl.enabled:
            cdl_year = nc.createVariable('cdl_year','i4',(time_dim,))
            cdl_year[:] = np.asarray(config.data.cdl.years)[time_df['icdl'].to_numpy()]
            cdl_year.long_name = 'year of the land cover used'
        if split_hours:
            nc.createDimension('local_hour',nlh)
            lh = nc.createVariable('local_hour','f8',('local_hour',))
            lh[:] = local_hours
        else:
            lh = nc.createVariable('local_hour','f8',('frame',))
            lh[:] = frame_df['local_hour'].to_numpy()
        lh.setncatts(dict(units='hour',long_name='local solar hour'))
        
        if any('channel' in field_dims[f] for f in arrays):
            nc.createDimension('channel',len(channel_df))
            channel = nc.createVariable('channel',str,('channel',))
            for i,name in enumerate(channel_df['name']):
                channel[i] = name
            channel.long_name = 'predictor channel'
            for col,dtype in [('scale','f8'),('psf_applied','i1')]:
                var = nc.createVariable(f'channel_{col}',dtype,('channel',))
                var[:] = channel_df[col].to_numpy()
            nc['channel_scale'].description = \
            'model input = physical predictor x channel_scale (cdl: channel_scales x cafo.scaling)'
            nc['channel_psf_applied'].description = '1 if the channel contribution is blurred by the psf'
            channel_units = nc.createVariable('channel_units',str,('channel',))
            coefficient_units = nc.createVariable('coefficient_units',str,('channel',))
            for i,(units,scale) in enumerate(zip(channel_df['units'],channel_df['scale'])):
                units = units if isinstance(units,str) else 'unknown' # nan in pandas
                channel_units[i] = scaled(units,scale)
                if units == '1':
                    coefficient_units[i] = dd_units or 'unknown'
                elif dd_units == f'{units} s-1':
                    coefficient_units[i] = 's-1'
                else:
                    coefficient_units[i] = f'({dd_units}) / ({units})'
                if not physical:
                    coefficient_units[i] = f'{dd_scale/scale:g} x {coefficient_units[i]}'
        
        if any(d[0] == 'model' for f,d in field_dims.items() if f in arrays):
            nmodel = next(arrays[f].shape[0] for f in arrays if field_dims[f][0] == 'model')
            nc.createDimension('model',nmodel)
            model = nc.createVariable('model','i4',('model',))
            model[:] = np.arange(nmodel)
            model.long_name = 'index of the model (fold/seed) in the Inferencer'
        
        if 'point_rate' in arrays:
            nsource = arrays['point_rate'].shape[-1]
            nc.createDimension('source',nsource)
            source = nc.createVariable('source','i8',('source',))
            if pss_df is not None:
                source[:] = pss_df.index.to_numpy()
                source.long_name = 'facility id'
                for col,name in [('latitude','source_lat'),('longitude','source_lon')]:
                    var = nc.createVariable(name,'f8',('source',))
                    var[:] = pss_df[col].to_numpy()
                if 'facilityName' in pss_df:
                    names = nc.createVariable('source_name',str,('source',))
                    for i,name in enumerate(pss_df['facilityName']):
                        names[i] = str(name)
            else:
                source[:] = np.arange(nsource)
                source.long_name = 'point-source index; give pss_df for facility ids'
        
        # data
        for field,value in arrays.items():
            if field == 'valid_mask':
                var = nc.createVariable(field,'u1',field_dims[field],zlib=True,complevel=4)
                var[:] = value.astype(np.uint8)
            else:
                var = nc.createVariable(
                    field,'f4',field_dims[field],zlib=True,complevel=4,fill_value=np.nan)
                var[:] = value.astype(np.float32)
            var.setncatts({k:v for k,v in field_attrs[field].items() if v is not None})
            if field != 'valid_mask' and not physical:
                var.stored_as = 'model units: physical value x scale'
        
        # global attributes from config
        window = dc.window or sc.domain
        specs = [f'({i},{o})' for i,o in time_df[['interval','offset']].drop_duplicates(
        ).itertuples(index=False)]
        attrs = {
            'title':f'IDS v05 inference, {dc.name}',
            'Conventions':'CF-1.8',
            'history':f'created {pd.Timestamp.now():%Y-%m-%d %H:%M}',
            'run_id':config.experiment.run_id,
            'dataset':dc.name,
            'stream':sc.name,
            'l3_path_pattern':sc.path_pattern,
            'grid_size':sc.grid_size,
            'west':window.west,'east':window.east,'south':window.south,'north':window.north,
            'base_year':config.data.base_year,
            'specs':', '.join(specs),
            'var_names':', '.join(sc.var_names),
            'var_scales':list(sc.var_scales),
            'units':'physical' if physical else 'model (physical x scale)',
            'n_models_averaged':int(np.asarray(out['predict']).shape[0]) if mean_models else 0,
            'xnames':', '.join(config.model.xnames),
            'yname':config.model.yname,
            'psf_idx':sc.get('psf_idx',0),
            'point_sources':int(config.model.point.enabled),
            'cdl_name_codes':str(config.data.cdl.name_codes) if config.data.cdl.enabled else 'None',
            'cafo_scaling':config.data.cdl.cafo.scaling if config.data.cdl.cafo.enabled else 1.,
            'random_error_method':sc.random_error.method
        }
        if dump_config:
            attrs.update({'config':yaml.safe_dump(config._config.to_dict(),sort_keys=False)})
        attrs.update(extra_attrs or {})
        nc.setncatts({k:_attr_value(v) for k,v in attrs.items()})