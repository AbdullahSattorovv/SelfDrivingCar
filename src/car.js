class Car{
   constructor(x,y,width,height,controlType,maxSpeed=3,color="blue"){
       this.x=x;
       this.y=y;
       this.width=width;
       this.height=height;

       this.speed=0;
       this.acceleration=0.2;
       this.maxSpeed=maxSpeed;
       this.friction=0.05;
       this.angle=0;
       this.damaged=false;

       this.color=color;
       this.controlType=controlType;
       if(controlType=="AI"){
           this.sensor=new Sensor(this);
           this.brain=null;
       }
       const driving=controlType=="DUMMY";
       this.controls={forward:driving,left:false,right:false,reverse:false};
       this.polygon=this.#createPolygon();
   }

   update(roadBorders,traffic){
       if(!this.damaged){
           this.#move();
           this.polygon=this.#createPolygon();
           this.damaged=this.#assessDamage(roadBorders,traffic);
       }
       if(this.sensor && this.brain && !this.damaged){
           this.sensor.update(roadBorders,traffic);
           const inputs=this.observe(this.brain);
           this.layers=NeuralNetwork.activations(inputs,this.brain);
           const [forward,left,right,reverse]=this.layers[this.layers.length-1];
           Object.assign(this.controls,{forward,left,right,reverse});
       }
   }

   /* Builds the policy input. A brain with 7k+2 inputs sees the last k ray frames, newest first. */
   observe(brain){
       const now=this.sensor.readings.map(s=>s==null?0:1-s.offset);
       const k=Math.max(1,Math.round((brain.sizes[0]-2)/this.sensor.rayCount));
       this.frames=[now,...(this.frames||[])].slice(0,k);
       while(this.frames.length<k) this.frames.push(now);
       return [...this.frames.flat(),this.speed/this.maxSpeed,Math.sin(this.angle)];
   }

   #assessDamage(roadBorders,traffic){
       for(let i=0;i<roadBorders.length;i++){
           if(polysIntersect(this.polygon,roadBorders[i])){
               return true;
           }
       }
       for(let i=0;i<traffic.length;i++){
           if(polysIntersect(this.polygon,traffic[i].polygon)){
               return true;
           }
       }
       return false;
   }

   #createPolygon(){
       const points=[];
       const rad=Math.hypot(this.width,this.height)/2;
       const alpha=Math.atan2(this.width,this.height);
       points.push({
           x:this.x-Math.sin(this.angle-alpha)*rad,
           y:this.y-Math.cos(this.angle-alpha)*rad
       });
       points.push({
           x:this.x-Math.sin(this.angle+alpha)*rad,
           y:this.y-Math.cos(this.angle+alpha)*rad
       });
       points.push({
           x:this.x-Math.sin(Math.PI+this.angle-alpha)*rad,
           y:this.y-Math.cos(Math.PI+this.angle-alpha)*rad
       });
       points.push({
           x:this.x-Math.sin(Math.PI+this.angle+alpha)*rad,
           y:this.y-Math.cos(Math.PI+this.angle+alpha)*rad
       });
       return points;
   }

   #move(){
       if(this.controls.forward){
           this.speed+=this.acceleration;
       }
       if(this.controls.reverse){
           this.speed-=this.acceleration;
       }

       if(this.speed>this.maxSpeed){
           this.speed=this.maxSpeed;
       }
       if(this.speed<-this.maxSpeed/2){
           this.speed=-this.maxSpeed/2;
       }

       if(this.speed>0){
           this.speed-=this.friction;
       }
       if(this.speed<0){
           this.speed+=this.friction;
       }
       if(Math.abs(this.speed)<this.friction){
           this.speed=0;
       }

       if(this.speed!=0){
           const flip=this.speed>0?1:-1;
           if(this.controls.left){
               this.angle+=0.03*flip;
           }
           if(this.controls.right){
               this.angle-=0.03*flip;
           }
       }

       this.x-=Math.sin(this.angle)*this.speed;
       this.y-=Math.cos(this.angle)*this.speed;
   }

   draw(ctx,sprite,drawSensor=false){
       if(this.sensor && drawSensor){
           this.sensor.draw(ctx);
       }
       ctx.save();
       ctx.translate(this.x,this.y);
       ctx.rotate(-this.angle);
       ctx.fillStyle=this.damaged?"gray":this.color;
       ctx.fillRect(-this.width/2+3,-this.height/2+3,this.width-6,this.height-6);
       if(sprite && sprite.complete && sprite.naturalWidth){
           ctx.drawImage(sprite,-this.width/2,-this.height/2,this.width,this.height);
       }
       ctx.restore();
   }
}
