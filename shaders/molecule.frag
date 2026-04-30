#version 330 core

precision mediump float;

in vec3 normal_interp;
in vec3 vertPos;
in vec3 colorInterp;
in vec2 texcoord_interp;

struct Material {
    vec3 ambient;
    vec3 diffuse;
    vec3 specular;
    float shininess;
};

uniform Material material;
uniform vec3 light_pos;
uniform int material_type;

out vec4 fragColor;

void main() {
    vec3 N = normalize(normal_interp);
    vec3 L = normalize(light_pos - vertPos);
    vec3 V = normalize(-vertPos);
    
    vec3 H = normalize(L + V);
    
    vec3 ambient = material.ambient;
    
    float NdotL = max(dot(N, L), 0.0);
    vec3 diffuse = material.diffuse * NdotL;
    
    float NdotH = max(dot(N, H), 0.0);
    float spec_power = material.shininess;
    if (material_type == 1) {
        spec_power = max(spec_power / 8.0, 4.0);
    }
    float spec = pow(NdotH, spec_power);
    vec3 specular = material.specular * spec;
    
    vec3 result = ambient + diffuse + specular;
    
    result += 0.1 * colorInterp;
    
    fragColor = vec4(result, 1.0);
}
