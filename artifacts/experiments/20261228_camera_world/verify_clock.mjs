// Exercise the offline worksheet against the independent calculator used for the report.
import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
const page = fs.readFileSync(new URL("clock.html", import.meta.url), "utf8");
const values = JSON.parse(fs.readFileSync(new URL("camera_cost.json", import.meta.url), "utf8"));
values.forecasts.economy=JSON.parse(fs.readFileSync(new URL("margin_cost.json",import.meta.url),"utf8")).projections;
const current=new URL("../20261228_ap16_candidate/priced.json",import.meta.url);
if(fs.existsSync(current)){
  const it=JSON.parse(fs.readFileSync(current,"utf8"));
  values.forecasts.instrument={work_seconds:it.updates,extra_seconds:it.fixed-values.charges.one_calibration};
}
const source=page.match(/<script>([\s\S]*?)<\/script>/)[1].split('const buttons=')[0];
const input=vm.runInNewContext(source+";({data,forecast})",{});
if(values.forecasts.instrument){
  const plan=values.forecasts.instrument.work_seconds>values.forecasts.economy.work_seconds?"instrument":"economy"
  assert.equal(input.data.plan,plan)
  assert.equal(input.data.presets.length,5)
}
for(const v of input.data.presets){
   const ref=values.forecasts[v.key];
   for(const count of [0,1,10]){
       for(const slow of [0,5]){
          const computed=input.forecast(v.short,v.long,count,slow);
          const seconds=ref.work_seconds*(1+slow/100)+ref.extra_seconds+count*values.charges.one_calibration;
          assert.ok(Math.abs(computed.total-seconds)<1e-7);
          assert.ok(Math.abs(input.forecast(v.short,computed.limit,count,slow).total-46800)<1e-7);
          assert.equal(computed.headroom>=0,seconds<=46800);
       }
   }
   console.log(v.key,"passed");
}
