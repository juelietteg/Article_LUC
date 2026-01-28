# Load useful stuff
from pathlib import Path
import xarray as xr
import geopandas as gpd
import pandas as pd
import numpy as np
import xesmf as xe
from cartopy import crs as crs  # Import ccrs here
from cartopy import feature as cfeat
from cartopy.io import img_tiles
from matplotlib import pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm, ListedColormap
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from IPython.display import HTML
xr.set_options(display_style='text')  # Pour un notebook qui s'affiche en statique
from scipy.ndimage.filters import gaussian_filter
from scipy.stats import pearsonr
import os
from shapely.geometry import mapping

#Useful paths
path_base ='/jarre/oasselin/FG2/data/'
fig_dir=path_base+'/tank/oasselin/FG2/Figures/'

j_path_base='/home/jgoulet/scripts_olivier/tous_les_scripts_olivier/'

#Useful Dictionnaries
model_dict = {
    "OUR": "CRM5-CLASS",
}

model_short = {
    "OUR": "CRCM5",
}

continent_short = {
    "e":"EU",
    "n":"NA"
}

continent_short_member = {
    "e":"EU",
    "f":"EU",
    "g":"EU",
    "h":"EU",
    "i":"EU",    
    "n":"NA",
    "o":"NA",
    "p":"NA",
    "q":"NA",
    "r":"NA"
#    "a":"NA" Shouldn't cause trouble
}

period_long = {
    "h":"historical",
    "p":"present",
    "o":"SSP1",
    "t":"SSP3"
}

vg_levs = {
    "1":"needleleaf",
    "2":"broadleaf",
    "3":"crop",
    "4":"grass"
}

#ncf var to long name + units
long_var = {
    "albs":"Surface Albedo",
    "dtr":"Diurnal Temperature Range (K)",
    "baresoilFrac":"Bare Soil Fraction",
    "capei":"Convective Available Potential Energy (J/kg)",
    "clw":"Mass Fraction of Cloud Liquid Water",
    "ef":"Evaporative Fraction",
    "hfdsl":"Ground Heat Fluxes (W/m$^2$)",
    "ts" :"Surface Temperature (K)",
    "tas" :"2m-Temperature (K)",
    "tasmin" :"Minimum Daily 2m-Temperature (K)",
    "tasmax" :"Maximum Daily 2m-Temperature (K)",
    "pr"  :"Precipitation (mm/d)",
    "prsn"  :"Snowfall Flux (mm/d)",
    "prc" :"Convective Precipitation (mm/d)",
    "prw" :"Atmosphere Water Vapor Content (kg/m$^2$)",
    "ps"  :"Surface Air Pressure (Pa)",
    "psl" :"Sea Level Pressure (Pa)",
    "pw"  :"Precipitable Water (kg/m$^2$)",
    "clt" :"Total Cloud Fraction",
    "dfq" :"Horizontal Divergence of Water Vapor Flux (mm/j)",
    "hfls":"Latent Heat Fluxes (W/m$^2$)",
    "hfss":"Sensible Heat Fluxes (W/m$^2$)",
    "hurs":"Near-Surface Relative Humidity (%)",
    "huss":"Near-Surface Specific Humidity",
    "mrro":"Run-off flux (mm/d)",    
    "mrros":"Surface Run-off flux (mm/d)",    
    "mrso":"Total Soil Moisture Content (kg/m$^2$)",
    "mrsos":"Moisture in upper 0.1 m (kg/m$^2$)",
    "mrtm":"Moisture in upper 2 m (kg/m$^2$)",
    "mrtfm":"Moisture between 2-5 m(kg/m$^2$)",
    "roughness" :"Roughness Length (m)",
    "rss" :"Net SW (W/m$^2$)",
    "rls" :"Net LW (W/m$^2$)",
    "rlds":"Downwelling Longwave Surface Radiation (W/m$^2$)",
    "rlus":"Upwelling Longwave Surface Radiation (W/m$^2$)",
    "rlut":"Outgoing TOA LW radiation (W/m$^2$)",
    "rsus":"Surface Upwelling SW Radiation (W/m$^2$)",
    "rsds":"Surface Downwelling SW Radiation (W/m$^2$)",
    "snc" :"Surface Snow Area Fraction (%)",
    "snd" :"Surface Snow Thickness (m)",
    "sfcWindmax":"Daily Maximum Near-Surface Wind Speed (m/s)",
    "evspsbl":"Evapotranspiration (mm/d)",
    "evspsblland":"Evapotranspiration, land-only (mm/d)",
    "uas":"Eastward Near-Surface Wind (m/s)",
    "vas":"Northward Near-Surface Wind (m/s)"
}


long_var_nounits = {
    "albs":"Surface Albedo",
    "dtr":"Diurnal Temperature Range",
    "baresoilFrac":"Bare Soil Fraction",
    "capei":"Convective Available Potential Energy",
    "clw":"Mass Fraction of Cloud Liquid Water",
    "ef":"Evaporative Fraction",
    "hfdsl":"Ground Heat Fluxes",
    "ts" :"Surface Temperature",
    "tas" :"2m-Temperature",
    "tasmin" :"Minimum Daily 2m-Temperature",
    "tasmax" :"Maximum Daily 2m-Temperature",
    "pr"  :"Precipitation",
    "prsn"  :"Snowfall Flux",
    "prc" :"Convective Precipitation",
    "prw" :"Atmosphere Water Vapor Content",
    "ps"  :"Surface Air Pressure",
    "psl" :"Sea Level Pressure",
    "pw"  :"Precipitable Water",
    "clt" :"Total Cloud Fraction",
    "dfq" :"Horizontal Divergence of Water Vapor Flux",
    "hfls":"Latent Heat Fluxes",
    "hfss":"Sensible Heat Fluxes",
    "hurs":"Near-Surface Relative Humidity",
    "huss":"Near-Surface Specific Humidity",
    "mrro":"Run-off flux",    
    "mrros":"Surface Run-off flux",    
    "mrso":"Total Soil Moisture Content",
    "mrsos":"Moisture in upper 0.1 m",
    "mrtm":"Moisture in upper 2 m",
    "mrtfm":"Moisture between 2-5 m",
    "roughness" :"Roughness Length",
    "rss" :"Net SW",
    "rls" :"Net LW",
    "rlds":"Downwelling Longwave Surface Radiation",
    "rlus":"Upwelling Longwave Surface Radiation",
    "rlut":"Outgoing TOA LW radiation",
    "rsus":"Surface Upwelling SW Radiation",
    "rsds":"Surface Downwelling SW Radiation",
    "snc" :"Surface Snow Area Fraction",
    "snd" :"Surface Snow Thickness",
    "sfcWindmax":"Daily Maximum Near-Surface Wind Speed",
    "evspsbl":"Evapotranspiration",
    "evspsblland":"Evapotranspiration, land-only",
    "uas":"Eastward Near-Surface Wind",
    "vas":"Northward Near-Surface Wind"
}




#Land mask
mask_path = {
    "EU":    "EU/erh/197900/sftlf_erh_197900_se.nc",
    "NA":    "NA/nrh/197900/sftlf_nrh_197900_se.nc"  
}


#Domain extent
extent = {
    "EU":[-9, 39, 36, 69],
    "NA":[-125, -70, 15, 70]
}


#Projections
path_proj=path_base+mask_path['EU']
ds_proj = xr.open_dataset(path_proj, drop_variables=['time_bnds'])

rotpole_EU = crs.RotatedPole(
    pole_longitude=ds_proj.rotated_pole.grid_north_pole_longitude,
    pole_latitude=ds_proj.rotated_pole.grid_north_pole_latitude,
)

#Projections
path_proj=path_base+mask_path['NA']
ds_proj_NA = xr.open_dataset(path_proj, drop_variables=['time_bnds'])

rotpole_NA = crs.RotatedPole(
    pole_longitude=ds_proj_NA.rotated_pole.grid_north_pole_longitude,
    pole_latitude=ds_proj_NA.rotated_pole.grid_north_pole_latitude,   
)



platecarree=crs.PlateCarree()


#Load data
def ldsm(var,cont,pilot,period):
    
    sim=cont+pilot+period
    
    path_var=path_base+continent_short_member[cont]+'/'+sim+'/*/stat/'+var+'_'+sim+'_*_sm.nc'
    
    ds_var = xr.open_mfdataset(path_var, drop_variables=['time_bnds'])
    var_monthly = ds_var[var+'_moy'] 
    return var_monthly


#Load inv
def ldinv(var,cont,pilot,period):
    
    sim=cont+pilot+period
    
    path_var=path_base+continent_short_member[cont]+'/'+sim+'/197900/'+var+'_'+sim+'_197900_se.nc'
    
    ds_var = xr.open_dataset(path_var, drop_variables=['time_bnds'])
    invar = ds_var[var] 
    return invar


#Perform yearly mean, including the weighting of different-length months
def yearly_mean(var_monthly):
    
    # Calculate the weighted average
    var_yearly = var_monthly.groupby('time.year').mean(dim='time')
    
    return var_yearly



#Perform seasonal mean, including the weighting of different-length months
def seasonal_mean(var_monthly):
    
    #Calculate the length of each month of data
    month_length = var_monthly.time.dt.days_in_month

    # Calculate the weights by grouping by 'time.season'.
    weights = month_length.groupby('time.season') / month_length.groupby('time.season').sum()

    # Test that the sum of the weights for each season is 1.0
    np.testing.assert_allclose(weights.groupby('time.season').sum().values, np.ones(4))

    # Calculate the weighted average
    var_season = (var_monthly * weights).groupby('time.season').sum(dim='time')
    
    return var_season



#Perform monthly mean, including the weighting of different-length months (februarys)
def monthly_mean(var_monthly):
    
    #Calculate the length of each month of data
    month_length = var_monthly.time.dt.days_in_month

    # Calculate the weights by grouping by 'time.season'.
    weights = month_length.groupby('time.month') / month_length.groupby('time.month').sum()

    # Test that the sum of the weights for each season is 1.0
    np.testing.assert_allclose(weights.groupby('time.month').sum().values, np.ones(12))

    # Calculate the weighted average
    var_monthly_ave = (var_monthly * weights).groupby('time.month').sum(dim='time')
    
    return var_monthly_ave



#Basic plot of season-average variables with save feature
def plt_seasonal(var_season,seasons,cont,vmin=-1,vmax=1,ncb=10,use_vs=0,cbar_label='',title='',pl=1,pl_path=fig_dir,pl_title='xxx',pl_format='png'):
    
    nrows=1
    ncols=len(seasons)
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    
    if(cont == 'a'):
        rotpole=rotpole_NA
    else:
        rotpole=rotpole_EU    
   
    for iseason, season in enumerate(seasons):
        
        #Produce plot  
        ax = fig.add_subplot(nrows,ncols,iseason+1, projection=rotpole)

        if(use_vs==1):
            im=ax.pcolormesh(var_season.rlon, var_season.rlat, var_season.sel(season=season), transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb), vmin=vmin, vmax=vmax)#, cmap=plt.cm.RdBu_r)
        else:
            im=ax.pcolormesh(var_season.rlon, var_season.rlat, var_season.sel(season=season), transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb))

        ax.set_extent(extent[continent_short_member[cont]],crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')

        props = dict(facecolor='white', alpha=0.9)
    #    ax.text(0.05, 0.85, sim_comp+'-'+sim_base, transform=ax.transAxes, fontsize=14,
    #            verticalalignment='top', bbox=props)
        ax.text(0.05, 0.85,season, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)
    if(cbar_label!=''):
        fig.subplots_adjust(bottom=0.10)
        cbar_ax = fig.add_axes([0.15, 0.05, 0.725, 0.025])  #[left, bottom, width, height] (fractions of fig width and heigth)
        cb=fig.colorbar(im, cax=cbar_ax, orientation='horizontal',extend='both') #label=long_var[var])#, fontsize=30)
        cb.set_label(label=cbar_label, size=14)#'large')
        cb.ax.tick_params(labelsize='large')

    if(title!=''):
        plt.suptitle(title,fontsize=22)

    if(pl==1):
        if(pl_format=='pdf'):
            fig.savefig(pl_path+pl_title+'.'+pl_format,bbox_inches='tight')            
        else:
            fig.savefig(pl_path+pl_title+'.'+pl_format,dpi=300,bbox_inches='tight') 


            
            
#Basic plot of season-average variables with save feature
def plt_map(var,cont,vmin=-1,vmax=1,ncb=10,use_vs=0,cbar_label='',title='',pl=1,pl_path=fig_dir,pl_title='xxx',pl_format='png'):
    
    nrows=1
    ncols=1
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    
    if(cont == 'a'):
        rotpole=rotpole_NA
    else:
        rotpole=rotpole_EU    
        
    #Produce plot  
    ax = fig.add_subplot(nrows,ncols,1, projection=rotpole)

    if(use_vs==1):
        im=ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb), vmin=vmin, vmax=vmax)#, cmap=plt.cm.RdBu_r)
    else:
        im=ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb))

    ax.set_extent(extent[continent_short_member[cont]],crs.PlateCarree())
    ax.coastlines()
    #ax.gridlines(draw_labels=False, color='grey')

    if(cbar_label!=''):
        fig.subplots_adjust(bottom=0.10)
        cbar_ax = fig.add_axes([0.15, 0.05, 0.725, 0.025])  #[left, bottom, width, height] (fractions of fig width and heigth)
        cb=fig.colorbar(im, cax=cbar_ax, orientation='horizontal',extend='both') #label=long_var[var])#, fontsize=30)
        cb.set_label(label=cbar_label, size=14)#'large')
        cb.ax.tick_params(labelsize='large')

    if(title!=''):
        plt.suptitle(title,fontsize=22)

    if(pl==1):
        if(pl_format=='pdf'):
            fig.savefig(pl_path+pl_title+'.'+pl_format,bbox_inches='tight')            
        else:
            fig.savefig(pl_path+pl_title+'.'+pl_format,dpi=300,bbox_inches='tight')             
            
            
            
            
#Mask all but land (keep only sftlf>lf_def)        
#def mask_water_og(var,cont,lf_def=85.):

#    sftlf=path_base+mask_path[continent_short_member[cont]]
#    ds_lf=xr.open_dataset(sftlf) 
#    var_masked = var.where(ds_lf.sftlf>lf_def)

#    return var_masked

            
#Mask all but land (keep only sftlf>lf_def)        
def mask_water(var,member,scenario,lf_def=85.):

    sftlf=path_base+continent_short_member[member]+'/'+member+scenario+'p/197900/sftlf_'+member+scenario+'p_197900_se.nc'
    ds_lf=xr.open_dataset(sftlf) 
    var_masked = var.where(ds_lf.sftlf>lf_def)

    return var_masked



#Mask all regions with weak LUC (keep only |luc|>luc_min)        
def mask_noluc(var,luc,lcs,luc_def=10.):

    luc_matrix=var*0 #just initialize to zero with same dimensions
    for lc in lcs:
#        luc_matrix=luc_matrix+xr.where(xr.ufuncs.fabs(luc[lc])>luc_def,x=1.,y=0.) 
        luc_matrix=luc_matrix+xr.where(abs(luc[lc])>luc_def,x=1.,y=0.) 
    var_masked=var.where(luc_matrix>0)    
    return var_masked


#Gaussian smoothing of seasonal variable. Could be generalized 
def mask_no_lc(var,levs,lcs,inv):
    
    dss = []
    for ilev, lev in enumerate(levs):
        lc_matrix= xr.where(inv[lcs[ilev]]>0.,x=1.,y=0.)
        var_mask = var.sel(lev=lev).where(lc_matrix>0)
        dss.append(var.sel(lev=lev).copy(data=var_mask))
    var_masked = xr.concat(dss, dim='lev')
    return var_masked



#Gaussian smoothing of seasonal variable. Could be generalized 
def smooth_var(var,seasons,gaussian_filter_sigma=2., order=0):
    
    dss = []
    for iseason, season in enumerate(seasons):
        var_smooth = gaussian_filter(var.sel(season=season), sigma=gaussian_filter_sigma, order=order)
        dss.append(var.sel(season=season).copy(data=var_smooth))
    var_smoothed = xr.concat(dss, dim='season')
    return var_smoothed








#Plot seasonal variable + snow contour. Suboptimal.
def plt_seasonal_snow_contour(var_season,seasons,cont,var_contour,vmin=-1,vmax=1,ncb=10,use_vs=0,cbar_label='',title='',smooth_snow_contour=0,levels=['50'],colors=['grey'],pl=1,pl_path=fig_dir,pl_title='xxx',pl_format='png'):
    
    nrows=1
    ncols=len(seasons)
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    
    if(cont == 'a'):
        rotpole=rotpole_NA
    else:
        rotpole=rotpole_EU    
   
    for iseason, season in enumerate(seasons):
        
        #Produce plot  
        ax = fig.add_subplot(nrows,ncols,iseason+1, projection=rotpole)

        if(use_vs==1):
            im=ax.pcolormesh(var_season.rlon, var_season.rlat, var_season.sel(season=season), transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb), vmin=vmin, vmax=vmax)#, cmap=plt.cm.RdBu_r)
        else:
            im=ax.pcolormesh(var_season.rlon, var_season.rlat, var_season.sel(season=season), transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb))

        if(smooth_snow_contour==1):
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour.sel(season=season), levels=levels, transform=rotpole,colors=colors)
                    
            
        ax.set_extent(extent[continent_short_member[cont]],crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')

        props = dict(facecolor='white', alpha=0.9)
    #    ax.text(0.05, 0.85, sim_comp+'-'+sim_base, transform=ax.transAxes, fontsize=14,
    #            verticalalignment='top', bbox=props)
        ax.text(0.05, 0.85,season, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)
    if(cbar_label!=''):
        fig.subplots_adjust(bottom=0.10)
        cbar_ax = fig.add_axes([0.15, 0.05, 0.725, 0.025])  #[left, bottom, width, height] (fractions of fig width and heigth)
        cb=fig.colorbar(im, cax=cbar_ax, orientation='horizontal') #label=long_var[var])#, fontsize=30)
        cb.set_label(label=cbar_label, size=14)#'large')
        cb.ax.tick_params(labelsize='large')

    if(title!=''):
        plt.suptitle(title,fontsize=22)

 
    if(pl==1):
        if(pl_format=='pdf'):
            fig.savefig(pl_path+pl_title+'.'+pl_format,bbox_inches='tight')            
        else:
            fig.savefig(pl_path+pl_title+'.'+pl_format,dpi=300,bbox_inches='tight')        

       
    
    
    
    
#Plot var list in a row
def plt_var_list(var,lcs,cont,vmin=-1,vmax=1,ncb=10,use_vs=0,cbar_label='',title=''):
    
    nrows=1
    ncols=len(lcs)
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    
    if(cont == 'n'):
        rotpole=rotpole_NA
    else:
        rotpole=rotpole_EU    
   
    for ilc, lc in enumerate(lcs):
        
        #Produce plot  
        ax = fig.add_subplot(nrows,ncols,ilc+1, projection=rotpole)

        if(use_vs==1):
            im=ax.pcolormesh(var.rlon, var.rlat, var[lc], transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb), vmin=vmin, vmax=vmax)#, cmap=plt.cm.RdBu_r)
        else:
            im=ax.pcolormesh(var.rlon, var.rlat, var[lc], transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb))

        ax.set_extent(extent[continent_short_member[cont]],crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')
        
        props = dict(facecolor='white', alpha=0.9)
        ax.text(0.05, 0.85,lc, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)
    if(cbar_label!=''):
        fig.subplots_adjust(bottom=0.10)
        cbar_ax = fig.add_axes([0.15, 0.05, 0.725, 0.025])  #[left, bottom, width, height] (fractions of fig width and heigth)
        cb=fig.colorbar(im, cax=cbar_ax, orientation='horizontal') #label=long_var[var])#, fontsize=30)
        cb.set_label(label=cbar_label, size=14)#'large')
        cb.ax.tick_params(labelsize='large')

    if(title!=''):
        plt.suptitle(title,fontsize=22)
        


def create_custom_cmap(ncb,colormap,vmin,vmax,v0):
    cmap = plt.cm.get_cmap(colormap,  ncb + 2)
    cmaplist = cmap(np.linspace(0, 1,  ncb + 2))
    
    # Create a mask for values between -v0 and v0
    mask = np.where((np.linspace(vmin, vmax, ncb+2) >= -v0) & (np.linspace(vmin, vmax, ncb+2) <= v0))


    # Set the color to white for masked values
    cmaplist[mask] = [1, 1, 1, 1]
    
    return ListedColormap(cmaplist)
    
def plt_luc_list(var,lcs,cont,vmin=-1,vmax=1,v0=0.1,ncb=10,use_vs=0,cbar_label='',cbar_ticks=None,cbar_width=0.01,colormap='RdBu_r', countries=0, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path=fig_dir, pl_title='xxx', pl_format='png',wspace=0.5):
    
    nrows=1
    ncols=len(lcs)
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    
    fig.subplots_adjust(right=0.9, wspace=wspace)

    
    if(cont == 'n'):
        rotpole=rotpole_NA
    else:
        rotpole=rotpole_EU    
   
    custom_cmap = create_custom_cmap(ncb=ncb,colormap=colormap,vmin=vmin,vmax=vmax,v0=v0)
    
    # Create a BoundaryNorm with extended values
    bounds = np.linspace(vmin, vmax, ncb + 1)
    norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')
    
    
    for ilc, lc in enumerate(lcs):
        
        #Produce plot  
        ax = fig.add_subplot(nrows,ncols,ilc+1, projection=rotpole)

        if(use_vs==1):
            im=ax.pcolormesh(var.rlon, var.rlat, var[lc], transform=rotpole, cmap=custom_cmap, vmin=vmin, vmax=vmax)#, cmap=plt.cm.RdBu_r)
        else:
            im=ax.pcolormesh(var.rlon, var.rlat, var[lc], transform=rotpole, cmap=custom_cmap)

        ax.set_extent(extent[continent_short_member[cont]],crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')
        if(countries==1):
            ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)  # Add country boundaries
                

        props = dict(facecolor='white', alpha=0.9)
        ax.text(0.05, 0.85, lc, transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)

    if cbar_label != '':
        # Change the fig.add_axes() call to create a colorbar on the right side
        cbar_ax = fig.add_axes([0.915, 0.2, cbar_width, 0.6])  # [left, bottom, width, height] (fractions of fig width and height)
        cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')  # label=long_var[var])#, fontsize=30)
        cb.set_label(label=cbar_label, size=14)  # 'large')
        cb.ax.tick_params(labelsize='large')

        
        # Set custom ticks on the colorbar
        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)
        
    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if(pl==1):
        if(pl_format=='pdf'):
            fig.savefig(pl_path+pl_title+'.'+pl_format,bbox_inches='tight')            
        else:
            fig.savefig(pl_path+pl_title+'.'+pl_format,dpi=300,bbox_inches='tight')   
                


def plt_luc_list_cities(var, lcs, cont, vmin=-1, vmax=1, v0=0.1, ncb=10, use_vs=0, cbar_label='', cbar_ticks=None, cbar_width=0.01, colormap='RdBu_r', countries=0, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='fig_dir', pl_title='xxx', pl_format='png', wspace=0.5, city_coords=None, city_markersize=5, city_marker_style='o', city_marker_color='red', city_offset_lon=0, city_offset_lat=0, city_text_size=12, city_name_color='red'):
  
    
    nrows = 1
    ncols = len(lcs)
    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    
    fig.subplots_adjust(right=0.9, wspace=wspace)

    if cont == 'n':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU
   
    custom_cmap = create_custom_cmap(ncb=ncb, colormap=colormap, vmin=vmin, vmax=vmax, v0=v0)
    
    # Create a BoundaryNorm with extended values
    bounds = np.linspace(vmin, vmax, ncb + 1)
    norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')
    
    for ilc, lc in enumerate(lcs):
        ax = fig.add_subplot(nrows, ncols, ilc+1, projection=rotpole)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var[lc], transform=rotpole, cmap=custom_cmap, vmin=vmin, vmax=vmax)
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var[lc], transform=rotpole, cmap=custom_cmap)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')
        if(countries==1):
            ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)  # Add country boundaries
        
        # Plot city locations if city_coords is passed
        if city_coords is not None:
            for city, coords in city_coords.items():
                ax.plot(coords['longitude_city'], coords['latitude_city'], city_marker_style, markersize=city_markersize, color=city_marker_color, transform=crs.PlateCarree())
                ax.text(coords['longitude_city']+city_offset_lon, coords['latitude_city']+city_offset_lat, city, color=city_name_color, transform=crs.PlateCarree(), fontsize=city_text_size)

        props = dict(facecolor='white', alpha=0.9)
        ax.text(0.05, 0.85, lc, transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)
    
    if cbar_label != '':
        # Change the fig.add_axes() call to create a colorbar on the right side
        cbar_ax = fig.add_axes([0.915, 0.2, cbar_width, 0.6])  # [left, bottom, width, height] (fractions of fig width and height)
        cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')  # label=long_var[var])#, fontsize=30)
        cb.set_label(label=cbar_label, size=14)  # 'large')
        cb.ax.tick_params(labelsize='large')

        
        # Set custom ticks on the colorbar
        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)
        
    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if(pl==1):
        if(pl_format=='pdf'):
            fig.savefig(pl_path+pl_title+'.'+pl_format,bbox_inches='tight')            
        else:
            fig.savefig(pl_path+pl_title+'.'+pl_format,dpi=300,bbox_inches='tight')   
                
       
        
#Plot lev list in a row
def plt_lev_list(var,levs,cont,vmin=-1,vmax=1,ncb=10,use_vs=0,cbar_label='',title=''):
    
    nrows=1
    ncols=len(levs)
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    
    if(cont == 'a'):
        rotpole=rotpole_NA
    else:
        rotpole=rotpole_EU    
   
    for ilev, lev in enumerate(levs):
        
       
        #Produce plot  
        ax = fig.add_subplot(nrows,ncols,ilev+1, projection=rotpole)

        if(use_vs==1):
            im=ax.pcolormesh(var.rlon, var.rlat, var.sel(lev=lev), transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb), vmin=vmin, vmax=vmax)#, cmap=plt.cm.RdBu_r)
        else:
            im=ax.pcolormesh(var.rlon, var.rlat, var.sel(lev=lev), transform=rotpole, cmap=plt.cm.get_cmap('RdBu_r', ncb))

        ax.set_extent(extent[continent_short_member[cont]],crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')

        props = dict(facecolor='white', alpha=0.9)
        ax.text(0.05, 0.85,vg_levs[str(lev)], transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)
        

    if(cbar_label!=''):
        fig.subplots_adjust(bottom=0.10)
        cbar_ax = fig.add_axes([0.15, 0.05, 0.725, 0.025])  #[left, bottom, width, height] (fractions of fig width and heigth)
        cb=fig.colorbar(im, cax=cbar_ax, orientation='horizontal') #label=long_var[var])#, fontsize=30)
        cb.set_label(label=cbar_label, size=14)#'large')
        cb.ax.tick_params(labelsize='large')

    if(title!=''):
        plt.suptitle(title,fontsize=22)
        
    
#Plots n variables from a list, eg. [erp['tas'],erp['ef']...] with a possibility of contours from some variable (eg. snow)    
def plt_luc_list_nvars(vars_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01):
    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    nrows = 1
    ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=0.5)

    if cont == 'a':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')

        subplot_position = ax.get_position()
        cbar_left = subplot_position.x1 + 0.02
        cbar_bottom = subplot_position.y0
        cbar_height = subplot_position.height
        cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[i], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')
            
            
            
def plt_luc_list_nvars_scb(vars_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, text_box=''):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    nrows = 1
    ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace)

    if cont == 'n':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        ims.append(im)

        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')

        if(text_box !=''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(0.05, 0.85,text_box[i], transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)        
        
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')
            

def plt_luc_list_nvars_scb_countries(vars_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=0, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, text_box=''):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    nrows = 1
    ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace)

    if cont == 'n':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        ims.append(im)

        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if countries == 1:
            ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)

        if(text_box !=''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(0.05, 0.85,text_box[i], transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)        
        
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')
                        
            
            
def plt_luc_list_nvars_scb_cities(vars_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, text_box='',city_coords=None, city_marker='o', city_marker_color='red', city_name_color='red',city_markersize=5, city_fontsize=12):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    nrows = 1
    ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace)

    if cont == 'n':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        ims.append(im)

        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        #ax.gridlines(draw_labels=False, color='grey')

        
        # Plot city locations if city_coords is passed
        if city_coords is not None:
            for city, coords in city_coords.items():
                ax.plot(coords['longitude_city'], coords['latitude_city'], marker=city_marker, color=city_marker_color, markersize=city_markersize, transform=crs.PlateCarree())
                ax.text(coords['longitude_city'], coords['latitude_city'], city, color=city_name_color, fontsize=city_fontsize, transform=crs.PlateCarree())        
        
        if(text_box !=''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(0.05, 0.85,text_box[i], transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props)        
        
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')
            
def plt_luc_list_nvars_scb_latlon(vars_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=1, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, cbar_pad=0.02, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None, cbar_label_size=12, cbar_tick_label_size=10):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    
    if nrows is None or ncols is None:
        nrows = 1
        ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)  # Adjust hspace value as needed

    if cont == 'n':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmins[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap)

        ims.append(im)

        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if(countries == 1):
            ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)  # Add country boundaries

        if(text_box != ''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(text_x, text_y, text_box[i], transform=ax.transAxes, fontsize=text_size,
                    verticalalignment='top', bbox=props)        
        
        # Remove the title from each subplot
        # ax.set_title(f'Variable {i + 1}', fontsize=title_size)  # Comment or remove this line to avoid default titles

        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + cbar_pad
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=cbar_label_size)
            cb.ax.tick_params(labelsize=cbar_tick_label_size)

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + cbar_pad
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=cbar_label_size)
        cb.ax.tick_params(labelsize=cbar_tick_label_size)

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')

    return fig



# def plt_luc_list_nvars_scb_latlon(vars_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=1, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, cbar_pad=0.02, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None, cbar_label_size=10, cbar_tick_label_size=8):

#     if add_contour is None:
#         add_contour = [0] * len(vars_list)

#     nvars = len(vars_list)
    
#     if nrows is None or ncols is None:
#         nrows = 1
#         ncols = nvars

#     fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
#     fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)  # Adjust hspace value as needed

#     if cont == 'n':
#         rotpole = rotpole_NA
#     else:
#         rotpole = rotpole_EU

#     ims = []
#     axes = []

#     for i, var in enumerate(vars_list):
#         custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

#         bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
#         norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

#         ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
#         axes.append(ax)

#         if use_vs == 1:
#             im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
#         else:
#             im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap)

#         ims.append(im)

#         if add_contour[i] == 1 and var_contour is not None:
#             ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

#         ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
#         ax.coastlines()
#         if(countries == 1):
#             ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)  # Add country boundaries

#         if(text_box != ''):
#             props = dict(facecolor='white', alpha=0.9)
#             ax.text(text_x, text_y, text_box[i], transform=ax.transAxes, fontsize=text_size,
#                     verticalalignment='top', bbox=props)        
        
#         if single_cbar != 1:
#             subplot_position = ax.get_position()
#             cbar_left = subplot_position.x1 + cbar_pad
#             cbar_bottom = subplot_position.y0
#             cbar_height = subplot_position.height
#             cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

#             cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
#             cb.set_label(label=cbar_labels[i], size=cbar_label_size)
#             cb.ax.tick_params(labelsize=cbar_tick_label_size)

#             if cbar_ticks is not None:
#                 cb.set_ticks(cbar_ticks)

#     if single_cbar == 1:
#         last_subplot_position = axes[-1].get_position()
#         cbar_left = last_subplot_position.x1 + cbar_pad
#         cbar_bottom = last_subplot_position.y0
#         cbar_height = last_subplot_position.height
#         shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

#         cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
#         cb.set_label(label=cbar_labels[-1], size=cbar_label_size)
#         cb.ax.tick_params(labelsize=cbar_tick_label_size)

#         if cbar_ticks is not None:
#             cb.set_ticks(cbar_ticks)

#     if title != '':
#         fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

#     if pl == 1:
#         if pl_format == 'pdf':
#             fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
#         else:
#             fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')


# # def plt_luc_list_nvars_scb_latlon(vars_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=1, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, cbar_pad=0.02, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None, cbar_label_size=10):

# #     if add_contour is None:
# #         add_contour = [0] * len(vars_list)

# #     nvars = len(vars_list)
    
# #     if nrows is None or ncols is None:
# #         nrows = 1
# #         ncols = nvars

# #     fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
# #     fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)  # Adjust hspace value as needed

# #     if cont == 'n':
# #         rotpole = rotpole_NA
# #     else:
# #         rotpole = rotpole_EU

# #     ims = []
# #     axes = []

# #     for i, var in enumerate(vars_list):
# #         custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

# #         bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
# #         norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

# #         ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
# #         axes.append(ax)

# #         if use_vs == 1:
# #             im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap,vmin=vmins[i],vmax=vmaxs[i])
# #         else:
# #             im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap)

# #         ims.append(im)

# #         if add_contour[i] == 1 and var_contour is not None:
# #             ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

# #         ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
# #         ax.coastlines()
# #         if(countries==1):
# #             ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)  # Add country boundaries
# #         #ax.gridlines(draw_labels=False, color='grey')

# #         if(text_box !=''):
# #             props = dict(facecolor='white', alpha=0.9)
# #             ax.text(text_x, text_y,text_box[i], transform=ax.transAxes, fontsize=text_size,
# #                 verticalalignment='top', bbox=props)        
        
# #         if single_cbar != 1:
# #             subplot_position = ax.get_position()
# #             cbar_left = subplot_position.x1 + cbar_pad #0.02
# #             cbar_bottom = subplot_position.y0
# #             cbar_height = subplot_position.height
# #             cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

# #             cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
# #             cb.set_label(label=cbar_labels[i], size=cbar_label_size)  # Use the cbar_label_size parameter
# #             cb.ax.tick_params(labelsize='large')

# #             if cbar_ticks is not None:
# #                 cb.set_ticks(cbar_ticks)

# #     if single_cbar == 1:
# #         last_subplot_position = axes[-1].get_position()
# #         cbar_left = last_subplot_position.x1 + cbar_pad #0.02
# #         cbar_bottom = last_subplot_position.y0
# #         cbar_height = last_subplot_position.height
# #         shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

# #         cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
# #         cb.set_label(label=cbar_labels[-1], size=cbar_label_size)  # Use the cbar_label_size parameter
# #         cb.ax.tick_params(labelsize='large')

# #         if cbar_ticks is not None:
# #             cb.set_ticks(cbar_ticks)

# #     if title != '':
# #         fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

# #     if pl == 1:
# #         if pl_format == 'pdf':
# #             fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
# #         else:
# #             fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')








    
            
def plt_luc_list_nvars_scb_latlon_agree(vars_list, agree_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=0, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None):
    
    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    
    if nrows is None or ncols is None:
        nrows = 1
        ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)

    if cont == 'n':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])
        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap)

        ims.append(im)

        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if countries == 1:
            ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)

        # Applying dot hatching where agree_list is 0
        if agree_list[i] is not None:
            # Use contourf to fill areas where agree_list is 0 with dots
            ax.contourf(var.lon, var.lat, agree_list[i], levels=[-0.5, 0.5], colors='none', hatches=['...'], transform=crs.PlateCarree())

        if text_box != '':
            props = dict(facecolor='white', alpha=0.9)
            ax.text(text_x, text_y, text_box[i], transform=ax.transAxes, fontsize=text_size,
                    verticalalignment='top', bbox=props)
            
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')
                        
            
            

            
def plt_luc_list_nvars_scb_latlon_twolevagree(vars_list, agree_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=0, countries_ls='-', countries_alpha=0.5, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, cbar_pad=0.02, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None,aglev0=-1.,aglev1=1.,aglev2=3.,hatches=['xx','..','']):
    
    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    
    if nrows is None or ncols is None:
        nrows = 1
        ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)

    if cont == 'n':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])
        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap, vmin=vmins[i], vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.lon, var.lat, var, transform=crs.PlateCarree(), cmap=custom_cmap)

        ims.append(im)

        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if countries == 1:
            ax.add_feature(cfeat.BORDERS, linestyle=countries_ls, alpha=countries_alpha)

        # Applying dot hatching where agree_list is 0
        if agree_list[i] is not None:
            # Use contourf to fill areas where agree_list is 0 with dots
            ax.contourf(var.lon, var.lat, agree_list[i], levels=[aglev0, aglev1, aglev2], colors='none', hatches=hatches, transform=crs.PlateCarree())

        if text_box != '':
            props = dict(facecolor='white', alpha=0.9)
            ax.text(text_x, text_y, text_box[i], transform=ax.transAxes, fontsize=text_size,
                    verticalalignment='top', bbox=props)
            
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + cbar_pad #0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + cbar_pad #0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')
                        
                        
            
            
            
def plt_list_agreement(vars_list, agre_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=0, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    
    if nrows is None or ncols is None:
        nrows = 1
        ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)  # Adjust hspace value as needed

    if continent_short_member[cont] == 'NA':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap,vmin=vmins[i],vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        ims.append(im)

        
        
        # Apply a mask to the agreement array where agreement is 1 (all simulations agree)
        masked_agreement = np.ma.masked_where(agre_list[i] == 1, agre_list[i])
        
        # Plot the masked array with hatching but without color (set alpha to 0)
        ax.pcolor(var.rlon, var.rlat, masked_agreement, hatch='xxx', alpha=0, transform=rotpole)
        
        
        
        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if(countries==1):
            ax.add_feature(cfeat.BORDERS, linestyle='--', alpha=0.5)  # Add country boundaries
        #ax.gridlines(draw_labels=False, color='grey')

        if(text_box !=''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(text_x, text_y,text_box[i], transform=ax.transAxes, fontsize=text_size,
                verticalalignment='top', bbox=props)        
        
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')            
            
#Two different hatches for two different levels of agreement
#Ex.: 4 members... 
#If 4/4 member agree (agre_list2==1), then no hatch
#If 3/4 member agree (agre_list2==0 but agre_list1==1), then hatch2='///'
#If less than than that (agre_list1==0), then hatch1='xxx'

def plt_list_agreement2(vars_list, agre_list1, agre_list2, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=0, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None, hatch1='xxx', hatch2='///'):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    
    if nrows is None or ncols is None:
        nrows = 1
        ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)  # Adjust hspace value as needed

    if continent_short_member[cont] == 'NA':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap,vmin=vmins[i],vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        ims.append(im)

        

        # Apply a mask where agre_list1 is 1, agre_list2 is 0, and neither is NaN
        masked_agreement1_one_agreement2_zero = np.ma.masked_where(
            (agre_list1[i] != 1) | (agre_list2[i] != 0) | np.isnan(agre_list1[i]) | np.isnan(agre_list2[i]), 
            agre_list1[i]
        )

        # Plot the masked array with hatching but without color (set alpha to 0)
        ax.pcolor(var.rlon, var.rlat, masked_agreement1_one_agreement2_zero, hatch=hatch2, alpha=0, transform=rotpole)

        # Apply a mask where agre_list1 is 0, and it is not NaN
        masked_agreement1_zero = np.ma.masked_where(
            (agre_list1[i] != 0) | np.isnan(agre_list1[i]), 
            agre_list1[i]
        )

        # Plot the masked array with different hatching but without color (set alpha to 0)
        ax.pcolor(var.rlon, var.rlat, masked_agreement1_zero, hatch=hatch1, alpha=0, transform=rotpole)


        
        
        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if(countries==1):
            ax.add_feature(cfeat.BORDERS, linestyle='--', alpha=0.5)  # Add country boundaries
        #ax.gridlines(draw_labels=False, color='grey')

        if(text_box !=''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(text_x, text_y,text_box[i], transform=ax.transAxes, fontsize=text_size,
                verticalalignment='top', bbox=props)        
        
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')            
                        
            
            

            
            
            
            
            
            
#Two different hatches for two different levels of agreement
#Ex.: 4 members... 
#If 4/4 member agree (agre_list2==1), then no hatch
#If 3/4 member agree (agre_list2==0 but agre_list1==1), then hatch2='///'
#If less than than that (agre_list1==0), then hatch1='xxx'

def plt_list_disagreement2(vars_list, disagree_list1, disagree_list2, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=0, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None, hatch1='///', hatch2='xxx'):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    
    if nrows is None or ncols is None:
        nrows = 1
        ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)  # Adjust hspace value as needed

    if continent_short_member[cont] == 'NA':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap,vmin=vmins[i],vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        ims.append(im)

        

        # Apply a mask where agre_list1 is 0, and it is not NaN
        masked_agreement1_zero = np.ma.masked_where(
            (disagree_list1[i] != 0) | np.isnan(disagree_list1[i]), 
            disagree_list1[i]
        )
        
        # Plot the masked array with hatching but without color (set alpha to 0)
        ax.pcolor(var.rlon, var.rlat, masked_agreement1_zero, hatch=hatch1, alpha=0, transform=rotpole)

        # Apply a mask where agre_list2 is 0, and it is not NaN
        masked_agreement2_zero = np.ma.masked_where(
            (disagree_list2[i] != 0) | np.isnan(disagree_list2[i]), 
            disagree_list2[i]
        )

        # Plot the masked array with different hatching but without color (set alpha to 0)
        ax.pcolor(var.rlon, var.rlat, masked_agreement2_zero, hatch=hatch2, alpha=0, transform=rotpole)
          
        
        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if(countries==1):
            ax.add_feature(cfeat.BORDERS, linestyle='--', alpha=0.5)  # Add country boundaries
        #ax.gridlines(draw_labels=False, color='grey')

        if(text_box !=''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(text_x, text_y,text_box[i], transform=ax.transAxes, fontsize=text_size,
                verticalalignment='top', bbox=props)        
        
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')            
                        

                
def plt_list_disagreement(vars_list, agre_list, cont, vmins, vmaxs, v0s, cmaps, cbar_labels, ncbs, var_contour=None, add_contour=None, level_contour=['50'], color_contour=['grey'], countries=0, title='', title_size=22., title_xpos=0.11, pl=1, pl_path='', pl_title='', pl_format='png', use_vs=1, cbar_ticks=None, cbar_width=0.01, single_cbar=1, wspace=0.5, hspace=0.5, text_box='', text_size=14, text_x=0.05, text_y=0.85, nrows=None, ncols=None):

    if add_contour is None:
        add_contour = [0] * len(vars_list)

    nvars = len(vars_list)
    
    if nrows is None or ncols is None:
        nrows = 1
        ncols = nvars

    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    fig.subplots_adjust(right=0.9, wspace=wspace, hspace=hspace)  # Adjust hspace value as needed

    if continent_short_member[cont] == 'NA':
        rotpole = rotpole_NA
    else:
        rotpole = rotpole_EU

    ims = []
    axes = []

    for i, var in enumerate(vars_list):
        custom_cmap = create_custom_cmap(ncb=ncbs[i], colormap=cmaps[i], vmin=vmins[i], vmax=vmaxs[i], v0=v0s[i])

        bounds = np.linspace(vmins[i], vmaxs[i], ncbs[i] + 1)
        norm = BoundaryNorm(bounds, custom_cmap.N, extend='both')

        ax = fig.add_subplot(nrows, ncols, i + 1, projection=rotpole)
        axes.append(ax)

        if use_vs == 1:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap,vmin=vmins[i],vmax=vmaxs[i])
        else:
            im = ax.pcolormesh(var.rlon, var.rlat, var, transform=rotpole, cmap=custom_cmap)

        ims.append(im)

        
        
        # Apply a mask to the agreement array where agreement is 0 and not NaN
        masked_agreement = np.ma.masked_where(
            (agre_list[i] != 0) | np.isnan(agre_list[i]), 
            agre_list[i]
        )
        
        # Plot the masked array with hatching but without color (set alpha to 0)
        ax.pcolor(var.rlon, var.rlat, masked_agreement, hatch='xxx', alpha=0, transform=rotpole)
        
        
        if add_contour[i] == 1 and var_contour is not None:
            ax.contour(var_contour.rlon, var_contour.rlat, var_contour, levels=level_contour, transform=rotpole, colors=color_contour)

        ax.set_extent(extent[continent_short_member[cont]], crs.PlateCarree())
        ax.coastlines()
        if(countries==1):
            ax.add_feature(cfeat.BORDERS, linestyle='--', alpha=0.5)  # Add country boundaries
        #ax.gridlines(draw_labels=False, color='grey')

        if(text_box !=''):
            props = dict(facecolor='white', alpha=0.9)
            ax.text(text_x, text_y,text_box[i], transform=ax.transAxes, fontsize=text_size,
                verticalalignment='top', bbox=props)        
        
        if single_cbar != 1:
            subplot_position = ax.get_position()
            cbar_left = subplot_position.x1 + 0.02
            cbar_bottom = subplot_position.y0
            cbar_height = subplot_position.height
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

            cb = fig.colorbar(im, cax=cbar_ax, orientation='vertical', extend='both')
            cb.set_label(label=cbar_labels[i], size=14)
            cb.ax.tick_params(labelsize='large')

            if cbar_ticks is not None:
                cb.set_ticks(cbar_ticks)

    if single_cbar == 1:
        last_subplot_position = axes[-1].get_position()
        cbar_left = last_subplot_position.x1 + 0.02
        cbar_bottom = last_subplot_position.y0
        cbar_height = last_subplot_position.height
        shared_cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])

        cb = fig.colorbar(im, cax=shared_cbar_ax, orientation='vertical', extend='both')
        cb.set_label(label=cbar_labels[-1], size=14)
        cb.ax.tick_params(labelsize='large')

        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)

    if title != '':
        fig.text(title_xpos, 0.5, title, fontsize=title_size, ha='center', va='center', rotation=90)

    if pl == 1:
        if pl_format == 'pdf':
            fig.savefig(pl_path + pl_title + '.' + pl_format, bbox_inches='tight')
        else:
            fig.savefig(pl_path + pl_title + '.' + pl_format, dpi=300, bbox_inches='tight')            
                            
        
            
def calculate_correlation(var_a, var_b):
    # Flatten the input variables for correlation calculation
    var_a_flat = var_a.values.flatten()
    var_b_flat = var_b.values.flatten()

    # Identify the NaN values in both variables
    nan_mask = np.isnan(var_a_flat) | np.isnan(var_b_flat)

    # Exclude NaN values using boolean indexing
    var_a_no_nan = var_a_flat[~nan_mask]
    var_b_no_nan = var_b_flat[~nan_mask]

    # Calculate Pearson correlation coefficient and p-value
    correlation_coefficient, p_value = pearsonr(var_a_no_nan, var_b_no_nan)

    return correlation_coefficient, p_value

def sign_agreement(dataset, n_agree, n_members):
    
    #Determine the threshold for n_agree members out of n_members to agree:
    threshold = 2*n_agree - n_members
        
    # Determine the sign of change for each member
    signs = dataset.apply(np.sign)
    
    # Sum the signs across the 'member' dimension
    sign_sum = signs.to_array(dim='member').sum(dim='member')
    
    # Apply the threshold: if the absolute value of the sum is greater or equal to the threshold,
    # then all (or more than the threshold) members agree on the sign of change.
    agreement = (abs(sign_sum) >= threshold).astype(int)
    
    # Check for NaNs across 'variable' dimension (which replaced 'member' when converting to array)
    isnan_array = np.isnan(dataset.to_array()).any(dim='variable')

    # If the input is NaN, the result should be NaN as well
    agreement = agreement.where(~isnan_array)
    
    return agreement