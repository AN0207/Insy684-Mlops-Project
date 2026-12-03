import {groups,parseBooking,formatPrediction,apiError} from './booking.js';
const form=document.querySelector('#booking'),fields=document.querySelector('#fields'),submit=document.querySelector('#submit'),error=document.querySelector('#error'),reset=document.querySelector('#reset');
const score=document.querySelector('#probability'),bar=document.querySelector('#bar'),decision=document.querySelector('#decision'),meta=document.querySelector('#meta');
let sample;
for(const [title,descriptors] of groups){
 const fieldset=document.createElement('fieldset'),legend=document.createElement('legend'),grid=document.createElement('div');
 legend.textContent=title;grid.className='fields';fieldset.append(legend,grid);fields.append(fieldset);
 for(const [key,label,type,options,max,optional] of descriptors){
  const wrapper=document.createElement('label');wrapper.textContent=label;
  const control=document.createElement(type==='select'?'select':'input');control.name=key;control.required=!optional;
  if(type==='select')for(const v of options){const option=document.createElement('option');option.value=v;option.textContent=key==='is_repeated_guest'?(v==='1'?'Yes':'No'):v;control.append(option);}
  else if(type==='text'){control.type='text';control.maxLength=100;}
  else{control.type='number';control.min=typeof options==='number'?options:0;control.step=type==='decimal'?'any':'1';if(max!==undefined)control.max=max;}
  wrapper.append(control);grid.append(wrapper);
 }
}
function clearResult(){score.textContent='—';bar.style.width='0%';decision.textContent='Submit a booking to see its risk.';decision.className='decision';meta.textContent='';}
function showError(message){error.textContent=message;error.hidden=false;}
function clearError(){error.hidden=true;error.textContent='';}
function fill(){if(!sample)return;for(const [k,v] of Object.entries(sample))form.elements.namedItem(k).value=v??'';clearResult();clearError();}
reset.addEventListener('click',fill);
form.addEventListener('input',()=>{clearResult();clearError();});
submit.disabled=true;reset.disabled=true;
try{const response=await fetch('booking.json');if(!response.ok)throw Error();sample=await response.json();fill();submit.disabled=false;reset.disabled=false;}catch{showError('Could not load the shared sample. Reload the page.');}
form.addEventListener('submit',async event=>{
 event.preventDefault();clearError();clearResult();
 let payload;try{payload=parseBooking(Object.fromEntries(new FormData(form)));}catch(e){showError(e.message);return;}
 submit.disabled=true;reset.disabled=true;for(const el of fields.querySelectorAll('input,select'))el.disabled=true;
 submit.textContent='Predicting…';
 try{
  const response=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),signal:AbortSignal.timeout(65000)});
  const data=await response.json().catch(()=>null);
  if(!response.ok)throw new Error(apiError(data,response.status));
  const prediction=formatPrediction(data??{});
  score.textContent=prediction.percentage;bar.style.width=prediction.width+'%';bar.style.background=prediction.flag?'#a33a23':'#16816b';
  decision.textContent=prediction.flag?'Follow-up recommended':'No follow-up required';decision.className='decision '+(prediction.flag?'high':'low');
  meta.textContent='Model version: '+(data.model_version??'unknown')+' · Request: '+(data.request_id??'unknown');
 }catch(e){showError(e.name==='TimeoutError'||e instanceof TypeError?'Unable to reach the prediction service. Check that the stack is running and try again.':e.message);}
 finally{submit.disabled=false;reset.disabled=false;for(const el of fields.querySelectorAll('input,select'))el.disabled=false;submit.textContent='Predict cancellation →';}
});
