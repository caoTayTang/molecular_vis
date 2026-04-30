#version 330 core

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 color;
layout(location = 2) in vec3 normal;
layout(location = 3) in vec2 texcoord;

uniform mat4 projection, modelview, model;
out vec3 normal_interp;
out vec3 vertPos;
out vec3 colorInterp;
out vec2 texcoord_interp;

void main(){
  colorInterp = color;
  texcoord_interp = texcoord;
  
  vec4 worldPos4 = model * vec4(position, 1.0);
  vec4 viewPos4 = modelview * vec4(position, 1.0);
  vertPos = vec3(viewPos4) / viewPos4.w;

  mat4 normal_matrix = transpose(inverse(modelview));
  normal_interp = vec3(normal_matrix * vec4(normal, 0.0));

  gl_Position = projection * viewPos4;
}
