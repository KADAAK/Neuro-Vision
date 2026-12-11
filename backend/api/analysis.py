from fastapi import APIRouter, HTTPException
from backend.config import settings
from backend.models.database import get_study, save_study
from backend.models.schemas import AnalysisResult
from backend.services.image_service import ImageLoadError, ImageService
from backend.services.segmentation_service import get_segmentation_service
from backend.services.tumor_analysis_service import TumorAnalysisService
from backend.services.distance_service import DistanceService
from backend.services.visualization_service import VisualizationService
from backend.services.xai_service import XAIService
from backend.services.conclusion_service import ConclusionService
from processing.preprocessing import preprocess
from processing.connected_components import detect_components

router=APIRouter(prefix="/api",tags=["analysis"])

@router.post("/analysis/{study_id}",response_model=AnalysisResult)
def analyze(study_id:str):
    study=get_study(study_id)
    if not study: raise HTTPException(404,"Study not found.")
    try: image,spacing=ImageService().load(settings.upload_dir/study["filename"])
    except ImageLoadError as exc: raise HTTPException(422,str(exc)) from exc
    segmentation=get_segmentation_service(); prepared=preprocess(image,spacing); mask=segmentation.predict(prepared.array); components=detect_components(mask)
    visual=VisualizationService().generate(study_id,prepared.array,mask,components,settings.processed_dir)
    xai=XAIService().generate(segmentation.model,study_id,prepared.array,settings.processed_dir,{k:(v.name if not isinstance(v,list) else [p.name for p in v]) for k,v in visual.items()})
    tumors=TumorAnalysisService().analyze(components,prepared.spacing); pairs=DistanceService().analyze(components,prepared.spacing)
    base="/files/"
    model_info=segmentation.model_info
    warning="AI-assisted research/prototype output only; it is not a diagnosis and does not replace a radiologist or neurosurgeon." if model_info["status"]=="trained" else "Mock segmentation only; results are not diagnostic."
    warnings=[warning] + ([] if components else ["No segmented regions detected by the segmentation model."])
    warnings.append("Explainable AI outputs are model-attribution aids and are not clinically validated.")
    conclusion=ConclusionService().build([tumor.model_dump() for tumor in tumors],model_info,xai,warnings)
    result=AnalysisResult(study_id=study_id,tumor_count=len(tumors),tumors=tumors,pairwise_analysis=pairs,model=model_info,image_shape=list(prepared.array.shape),voxel_spacing=list(prepared.spacing) if prepared.spacing else None,original_image_url=base+visual["original"].name,segmentation_url=base+visual["segmentation"].name,annotated_image_url=base+visual["annotated"].name,boundary_image_url=base+visual["boundary"].name,warnings=warnings,metadata={"xai":xai,"conclusion":conclusion})
    payload=result.model_dump(); payload["metadata"]["assets"]={k:[p.name for p in v] if isinstance(v,list) else v.name for k,v in visual.items()}
    payload["metadata"]["assets"].update({key: value.rsplit("/",1)[-1] for key,value in xai["images"].items() if key in {"gradcam","heatmap","gradcam_heatmap","gradcam_overlay","heatmap_heatmap","heatmap_overlay","lime","lime_heatmap","shap","shap_heatmap"} and value})
    save_study(study_id,study["filename"],payload)
    return result

@router.get("/analysis/{study_id}",response_model=AnalysisResult)
def analysis_result(study_id:str):
    study=get_study(study_id)
    if not study or not study["analysis"]: raise HTTPException(404,"Analysis not found. Run analysis first.")
    return AnalysisResult.model_validate(study["analysis"])
