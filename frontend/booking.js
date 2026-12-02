export const months = ['January','February','March','April','May','June','July','August','September','October','November','December'];
export const groups = [
 ['Reservation', [['hotel','Hotel','select',['Resort Hotel','City Hotel']],['lead_time','Lead time (days)','int'],['arrival_date_year','Arrival year','int',1,9999],['arrival_date_month','Arrival month','select',months],['arrival_date_day_of_month','Arrival day','int',1,31],['stays_in_weekend_nights','Weekend nights','int'],['stays_in_week_nights','Weekday nights','int'],['reserved_room_type','Reserved room type','text'],['adr','Average daily rate','decimal']]],
 ['Guests', [['adults','Adults','int'],['children','Children (optional)','int',0,undefined,true],['babies','Babies','int'],['country','Country code (optional)','text',undefined,undefined,true],['is_repeated_guest','Returning guest','select',['0','1']],['previous_cancellations','Previous cancellations','int'],['previous_bookings_not_canceled','Previous completed bookings','int']]],
 ['Booking channel', [['meal','Meal plan','text'],['market_segment','Market segment','text'],['deposit_type','Deposit type','text'],['agent','Agent ID (optional)','int',0,undefined,true],['company','Company ID (optional)','int',0,undefined,true],['customer_type','Customer type','text']]],
];
export function parseBooking(values) {
 const result = {};
 for (const [,fields] of groups) for (const [key,label,type,options,max,optional] of fields) {
  const raw = String(values[key] ?? '').trim();
  if (!raw) { if(optional){result[key]=null;continue;} throw new Error(label+' is required.'); }
  if(type==='int'||type==='decimal'||key==='is_repeated_guest'){
   const n=Number(raw), min=typeof options==='number'?options:0;
   if(!Number.isFinite(n)||n<min||(max!==undefined&&n>max)||((type==='int'||key==='is_repeated_guest')&&!Number.isSafeInteger(n))) throw new Error(label+' must be a valid '+(type==='decimal'?'number':'whole number')+'.');
   if(key==='is_repeated_guest'&&![0,1].includes(n)) throw new Error('Returning guest must be 0 or 1.');
   result[key]=n;
  }else{
   if(type==='select'&&!options.includes(raw))throw new Error(label+' is invalid.');
   if(raw.length>100)throw new Error(label+' is too long.');
   result[key]=raw;
  }
 }
 const y=result.arrival_date_year,m=months.indexOf(result.arrival_date_month),d=result.arrival_date_day_of_month;
 const date=new Date(0);date.setUTCFullYear(y,m,d);
 if(date.getUTCFullYear()!==y||date.getUTCMonth()!==m||date.getUTCDate()!==d)throw new Error('Please enter a valid arrival date.');
 if(result.adults+(result.children??0)+result.babies===0)throw new Error('A booking must have at least one guest.');
 return result;
}
export function formatPrediction(data){
 const p=data.cancellation_probability;
 if(typeof p!=='number'||!Number.isFinite(p)||p<0||p>1||typeof data.flag_for_follow_up!=='boolean')throw new Error('The API returned an invalid prediction.');
 return {percentage:(p*100).toFixed(1)+'%', width:p*100,flag:data.flag_for_follow_up};
}
export function apiError(data,status){
 if(Array.isArray(data?.detail))return data.detail.map(e=>[e.loc?.filter(x=>x!=='body').join(' · '),e.msg].filter(Boolean).join(': ')).join('\n');
 return typeof data?.detail==='string'?data.detail:'Prediction unavailable (HTTP '+status+'). Please try again.';
}
